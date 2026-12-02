"""Rena (renav2: one 6-joint arm with a parallel gripper on a mobile base, three cameras) for pi0.5.

Inputs, keyed as the dataset and rena_vla_client's RenaV2InferenceClient both key them:
- observation.images.image_0 (right base camera, 480x640), .image_1 (wrist, 480x640), .image_2 (left base camera,
  640x480), RGB
- observation.state: [7], the six arm joints (rad) then the gripper
- prompt
- actions: [action_horizon, 7], absolute joint targets then the gripper (training only)
- task_stage: the frame's stage index in rena_task_grammar.STAGES, for the stage head (training only)
- target_boxes: optional {camera: [x0, y0, x1, y1]} as fractions of that camera's image, the target outlined in
  magenta on each camera that sees it (AutolabelPrompt with boxes_in="image" in training, the client at serving)

The cameras fill pi0.5's three slots as rena-training's renav2 does: image_0 the base slot, the wrist the left wrist
slot, image_2 the right wrist slot.

Outputs: actions [action_horizon, 7], and with the stage head's logits, stage_probs over STAGES and task_stage, their
argmax, as rena-training's serving returns them.
"""

from collections.abc import Callable
import dataclasses
import functools
import json
import logging
import pathlib
import re
import time
from typing import Literal, Protocol

import einops
import numpy as np
from openpi_client import base_policy as _base_policy

from openpi import transforms

CAMERAS = {"base_0_rgb": "image_0", "left_wrist_0_rgb": "image_1", "right_wrist_0_rgb": "image_2"}


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def draw_box(image: np.ndarray, box) -> np.ndarray:
    """The box outlined on a copy of the image, about 2 px wide once pi0.5 scales the image to 224; magenta, as the
    rena arm is red."""
    h, w = image.shape[:2]
    t = max(2, round(max(h, w) / 112))
    x0, x1 = (int(np.clip(round(v * w), 0, w)) for v in (box[0], box[2]))
    y0, y1 = (int(np.clip(round(v * h), 0, h)) for v in (box[1], box[3]))
    out = image.copy()
    for rows, cols in (
        (slice(y0, y0 + t), slice(x0, x1)),
        (slice(max(y0, y1 - t), y1), slice(x0, x1)),
        (slice(y0, y1), slice(x0, x0 + t)),
        (slice(y0, y1), slice(max(x0, x1 - t), x1)),
    ):
        out[rows, cols] = (255, 0, 255)
    return out


@dataclasses.dataclass(frozen=True)
class RenaInputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        boxes = data.get("target_boxes") or {}
        images = {cam: _parse_image(data[f"observation.images.{cam}"]) for cam in CAMERAS.values()}
        images = {cam: draw_box(im, boxes[cam]) if cam in boxes else im for cam, im in images.items()}
        # The model's grounded_rgb input carries no rena camera: blank and masked out, so it changes no output.
        inputs = {
            "image": {slot: images[cam] for slot, cam in CAMERAS.items()}
            | {"grounded_rgb": np.zeros_like(images[CAMERAS["base_0_rgb"]])},
            "image_mask": dict.fromkeys(CAMERAS, np.True_) | {"grounded_rgb": np.False_},
            "state": np.asarray(data["observation.state"], dtype=np.float32),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
            inputs["action_loss_mask"] = np.True_
        if "task_stage" in data:
            inputs["task_stage"] = np.asarray(data["task_stage"], dtype=np.int32)
        for key in ("prompt", "drop_state", "annotation"):
            if key in data:
                inputs[key] = data[key]
        return inputs


@dataclasses.dataclass(frozen=True)
class RenaOutputs(transforms.DataTransformFn):
    def __call__(self, data: dict) -> dict:
        out = {"actions": np.asarray(data["actions"][:, :7])}
        if "stage_logits" in data:
            logits = np.asarray(data["stage_logits"], dtype=np.float64)
            probs = np.exp(logits - logits.max())
            out["stage_probs"] = (probs / probs.sum()).astype(np.float32)
            out["task_stage"] = int(probs.argmax())
        return out


def make_rena_example() -> dict:
    """A request as rena_vla_client sends it, once the server has decoded its JPEG images."""
    return {
        "observation.images.image_0": np.zeros((480, 640, 3), np.uint8),
        "observation.images.image_1": np.zeros((480, 640, 3), np.uint8),
        "observation.images.image_2": np.zeros((640, 480, 3), np.uint8),
        "observation.state": np.zeros(7, np.float32),
        "prompt": "pick toy fruit",
    }


def without_parentheticals(text: str) -> str:
    """argus's text without the parentheticals it tells like objects apart with ("(left)"), as commands drop them."""
    return re.sub(r"\s*\(.*?\)", "", text)


def annotation(
    rec: dict, frame: int, *, boxes: bool, names: dict[str, str] | None = None, prompt: str | None = None
) -> str:
    """A frame's annotation for the backbone's language targets, from its rena-autolabel labels. Located first, as
    pi0.5 and PaliGemma's detection put it: with boxes, the skill target's box on each camera that sees it from the
    clean track, as PaliGemma <loc> tokens over the padded square input. Then the skill phrased as argus phrases its
    commands, which pi05_base already predicts better than the task grammar's terse form, with argus's names or the
    instruction's where `names` gives them (autolabel_prompts.class_names). Then the phase of argus's timeline the frame
    is in, where the labels carry the timeline. The skill is left out when `prompt` already states it with these names
    or more specific ones, so the target never asks for a copy of the prompt:

        Right: <loc..>x4 Wrist: <loc..>x4; pick up the white plush lamb toy; lower and release: teal plush toy, into the bin
    """
    from autolabel_prompts import CAMS
    from autolabel_prompts import Mix
    from autolabel_prompts import boxes_at
    from autolabel_prompts import loc_box
    from autolabel_prompts import skill_at
    from autolabel_prompts import skill_text

    if (sk := skill_at(rec, frame)) is None:
        return ""
    parts = []
    if boxes:
        found = boxes_at(sk, frame, "track")
        views = [
            f"{name}: {loc_box(found[c]['box'], rec['image_sizes'][c], Mix.input_px)}"
            for name, c in CAMS
            if found.get(c)
        ]
        if views:
            parts.append(" ".join(views))
    if prompt not in (skill_text(sk, names=names), skill_text(sk)):
        obj, container = ((names or {}).get(k, sk.get(k)) for k in ("object", "container"))
        parts.append(f"pick up the {obj}" if sk["name"] == "pick" else f"place the {obj} in the {container}")
    t = frame / rec["fps"]
    timeline = (rec.get("argus_labels") or {}).get("timeline") or []
    if row := next((r for r in timeline if r["start_s"] <= t < r["end_s"]), None):
        where = " ".join(x for x in (row.get("spatial_relation"), row.get("destination")) if x)
        parts.append(without_parentheticals(f"{row['action']}: {row['object']}" + (f", {where}" if where else "")))
    return "; ".join(parts)


@dataclasses.dataclass(frozen=True)
class AutolabelPrompt(transforms.DataTransformFn):
    """Each training frame's prompt, sampled afresh every time the frame is drawn from rena-autolabel's labels
    (meta/autolabel.jsonl beside the dataset, autolabel_prompts.sample: the task, the skill, or the skill with the
    target's box per camera), and with probability state_dropout the state left out of the prompt (TokenizePrompt's
    drop_state). boxes_in "text" writes the boxes into the prompt as PaliGemma <loc> tokens, "image" passes them as
    target_boxes for RenaInputs to draw, "none" never draws a box prompt: the skill prompt takes its share. With
    annotate, the frame's annotation for the backbone's target, with the boxes only when the prompt gives none; with
    state_in_prompt as well, only on frames whose prompt leaves the state out, since pi05_base answers a prompt that
    carries the state with actions, not language.
    It is a repack transform, so it never runs at serving time.

    autolabel_prompts (rena-autolabel/packages/autolabel-prompts) and rena_task_grammar must be importable."""

    labels_path: str
    state_dropout: float = 0.0
    boxes_in: Literal["text", "image", "none"] = "text"
    # Fixes each frame's draw, for evaluations that must give every model the same prompts.
    seed: int | None = None
    annotate: bool = False
    state_in_prompt: bool = False

    @functools.cached_property
    def _records(self) -> dict[int, dict]:
        lines = pathlib.Path(self.labels_path).read_text().splitlines()
        return {(rec := json.loads(line))["episode_index"]: rec for line in lines}

    @property
    def mix(self):
        from autolabel_prompts import Mix

        return Mix(skill=Mix.skill + Mix.boxes, boxes=0.0) if self.boxes_in == "none" else Mix()

    def __call__(self, data: dict) -> dict:
        from autolabel_prompts import sample
        from autolabel_prompts import with_boxes

        data = dict(data)
        episode, frame = int(data.pop("episode_index")), int(data.pop("frame_index"))
        # fresh entropy by default: DataLoader workers share numpy's global seed
        rng = np.random.default_rng(None if self.seed is None else (self.seed, episode, frame))
        if (rec := self._records.get(episode)) is not None:
            text, boxes = sample(rec, frame, rng, self.mix)
            if self.boxes_in == "text":
                data["prompt"] = with_boxes(text, boxes, rec["image_sizes"], self.mix.input_px)
            else:
                data["prompt"], data["target_boxes"] = text, boxes
        if self.annotate:
            from autolabel_prompts import class_names

            # the instruction's names as often as the prompts use them, drawn after the prompt's so those stay as they were
            names = class_names(rec) if rec is not None and rng.random() < self.mix.class_names else None
            data["annotation"] = (
                "" if rec is None else annotation(rec, frame, boxes=not boxes, names=names, prompt=text)
            )
        data["drop_state"] = bool(rng.random() < self.state_dropout)
        if self.annotate and self.state_in_prompt and not data["drop_state"]:
            data["annotation"] = ""
        return data


@dataclasses.dataclass(frozen=True)
class SplitPrevAction(transforms.DataTransformFn):
    """Training's action sequence carries one step before the frame (DataConfig.action_lookback 1): that step's
    command becomes observation.prev_action, as a client sends it, and the rest the actions. A repack transform."""

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        return {**data, "observation.prev_action": actions[..., 0, :], "actions": actions[..., 1:, :]}


@dataclasses.dataclass(frozen=True)
class AnchorOnCommand(transforms.DataTransformFn):
    """The joint state replaced by the joint targets commanded the step before (observation.prev_action), so actions
    are relative to the last command, not to where the arm sagged or lagged to; the gripper stays measured. The
    policy's state is that command from here on, also in the outputs, where AbsoluteActions adds it back."""

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        prev = np.asarray(data.pop("observation.prev_action"), dtype=np.float32)
        state = np.array(data["observation.state"], dtype=np.float32)
        state[..., :6] = prev[..., :6]
        data["observation.state"] = state
        return data


# rena-control's rena_safety.joint_region.clamp_to_work_zone: the work zone's joint_2 edge, -0.71, less its 0.03 margin.
J2_HELD_MAX = -0.74


# A simulated arm this far from its last command (any joint) has been reset: it tracks a played chunk's last step to
# well under this once the chunk holds.
SIM_NEW_TRIAL_RAD = 0.3


def sim_same_trial(prompt: str | None, last_prompt: str | None, last_command: np.ndarray | None, state) -> bool:
    """Whether a simulator's request continues the trial of the last one: the same prompt, the arm not reset."""
    return (
        prompt == last_prompt
        and last_command is not None
        and float(np.abs(last_command[:6] - np.asarray(state, dtype=np.float32)[:6]).max()) <= SIM_NEW_TRIAL_RAD
    )


def held_last_step(actions) -> np.ndarray:
    """A chunk's last step as the node holds it: joint_2 kept out of the safety shell."""
    last = np.asarray(actions)[-1].copy()
    last[1] = min(last[1], J2_HELD_MAX)
    return last


class CommandAnchor(_base_policy.BasePolicy):
    """Gives an anchor="command" policy observation.prev_action, the robot's last commanded target, which rena's
    clients do not send. They play a chunk to its end at the dataset's fps, hold its last step and ask again, so a
    request that comes from one chunk's playing time to `late_s` past it gets the last step of the chunk this returned
    before. Any other request gets the measured joints, as a recording's first frame did: a sooner one played a chunk
    cut short at the safety shell, a later one followed a return to pre-pick or starts a new trial, and so does a new
    prompt. In the training data the arm lags its command by 0.1 rad typically and 0.7 rad at the 99th percentile, so
    the distance between them cannot tell these cases apart. The node holds joint_2 out of the shell before it plays a
    chunk, so the last command is that held one; unheld, a policy pushing into the shell would anchor each chunk
    further in.

    With sim, the clock says nothing (a simulator plays chunks at its own pace): a request with the same prompt gets
    the last step unless the arm is more than SIM_NEW_TRIAL_RAD from it, as after a reset for a new trial."""

    def __init__(self, policy: _base_policy.BasePolicy, fps: float = 25.0, late_s: float = 1.0, *, sim: bool = False):
        self._policy, self._fps, self._late_s, self._sim = policy, fps, late_s, sim
        self._prompt: str | None = None
        self._last_command: np.ndarray | None = None
        self._chunk_s = 0.0
        self._replied = -np.inf

    @property
    def metadata(self) -> dict:
        return self._policy.metadata

    def for_connection(self) -> "CommandAnchor":
        """This anchor for one client, with its own last command: clients sharing one would anchor on each other's."""
        return CommandAnchor(self._policy, self._fps, self._late_s, sim=self._sim)

    def infer(self, obs: dict) -> dict:
        prompt = obs.get("prompt")
        waited = time.monotonic() - self._replied
        if self._sim:
            played = sim_same_trial(prompt, self._prompt, self._last_command, obs["observation.state"])
        else:
            played = prompt == self._prompt and self._chunk_s <= waited <= self._chunk_s + self._late_s
        prev = self._last_command if played else obs["observation.state"]
        out = self._policy.infer({**obs, "observation.prev_action": np.asarray(prev, dtype=np.float32)})
        self._prompt, self._last_command = prompt, held_last_step(out["actions"])
        self._chunk_s = len(out["actions"]) / self._fps
        self._replied = time.monotonic()
        return out


# The base cameras: fixed to the body, so a box from a trial's first frame holds until the object moves. The wrist
# camera moves with the arm, so its box holds only for the frame it was found on.
STATIC_BOX_CAMERAS = ("image_0", "image_2")
WRIST_CAMERA = "image_1"
_PICK = re.compile(r"^pick (?P<obj>.+)$")
_PLACE = re.compile(r"^place (?P<obj>.+) (?P<prep>in|on) (?P<dest>.+)$")
_HAS_BOXES = re.compile(r" at (?:Right|Left|Wrist): <loc\d{4}>")


def box_question(prompt: str) -> tuple[str, str] | None:
    """(command, what) to ask a pointer for a skill prompt's target, as rena-autolabel's deploy boxes were asked: the
    object for "pick X", the container for "place X in Y"; None for a whole task or a prompt that has its boxes."""
    if " and place " in prompt or _HAS_BOXES.search(prompt):
        return None
    if m := _PLACE.match(prompt):
        return f"place the {m['obj']} {m['prep']} the {m['dest']}", f"the {m['dest']}"
    if m := _PICK.match(prompt):
        return f"pick up the {m['obj']}", f"the {m['obj']}"
    return None


def nameless_prompt(prompt: str) -> str:
    """A pick or place skill prompt as training's nameless box prompts put it (autolabel_prompts.skill_text): the box
    names the target, so "pick X" is "pick object" and "place X in Y" is "place X in container"."""
    from rena_task_grammar import compose

    if m := _PLACE.match(prompt):
        return compose("place", m["obj"], "container")
    return compose("pick", "object")


class WristSource(Protocol):
    """Where the wrist box comes from after a trial's first request (wrist_tracker.WristTracker through a TrackerClient):
    start() gives it that request's frames and Gemini's box in each camera that sees the target, latest() is its newest
    wrist box with its age in s."""

    def start(self, frames: dict[str, np.ndarray], boxes: dict[str, list[float]]) -> None: ...

    def stop(self) -> None: ...

    def latest(self) -> tuple[list[float] | None, float]: ...


class StaticBoxes(_base_policy.BasePolicy):
    """A rena policy whose pick and place skill prompts get the target's box on the base cameras, as training's box
    prompts gave it: <loc> tokens after the prompt (boxes_in "text") or outlines RenaInputs draws (boxes_in "image").
    The boxes come from `locate` (images by camera, command, what -> box or None by camera) once per trial, on its
    first request, and stay for the rest of it. With wrist_first, that first request also gets the wrist camera's box:
    it is found on the very frame the policy sees, and training's boxes were up to 2 s old, while the next request
    comes a chunk (2 s) later with the arm moved. With a wrist_tracker, later requests get the tracker's newest wrist
    box, while it is no older than training's were (wrist_max_age_s). A trial starts when the prompt changes or after a
    pause in requests longer than `new_trial_after_s`, or with sim when the arm has been reset (sim_same_trial: a
    simulator's requests come at its own pace); other prompts pass through. With nameless, the policy gets the prompt
    without the target's name (nameless_prompt), as a third of training's box prompts were; the locate still gets it."""

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        locate: Callable[[dict[str, np.ndarray], str, str], dict[str, list[float] | None]],
        boxes_in: Literal["text", "image"],
        new_trial_after_s: float = 5.0,
        *,
        wrist_first: bool = False,
        wrist_tracker: WristSource | None = None,
        wrist_max_age_s: float = 2.0,
        sim: bool = False,
        nameless: bool = False,
    ):
        self._policy, self._locate, self._boxes_in, self._sim = policy, locate, boxes_in, sim
        self._nameless = nameless
        self._new_trial_after_s = new_trial_after_s
        self._tracker, self._wrist_max_age_s = wrist_tracker, wrist_max_age_s
        wrist = wrist_first or wrist_tracker is not None
        self._wrist_first = wrist_first
        self._cameras = (*STATIC_BOX_CAMERAS, WRIST_CAMERA) if wrist else STATIC_BOX_CAMERAS
        self._prompt: str | None = None
        self._boxes: dict[str, list[float]] = {}
        self._sizes: dict[str, tuple[int, int]] = {}
        self._last = -np.inf
        self._last_command: np.ndarray | None = None

    @property
    def metadata(self) -> dict:
        return self._policy.metadata

    def for_connection(self) -> "StaticBoxes":
        """These boxes for one client, with its own trial: clients sharing one would take each other's boxes, or start
        a trial, and its Gemini call, on nearly every request. The wrist tracker stays shared."""
        inner = self._policy.for_connection() if hasattr(self._policy, "for_connection") else self._policy
        return StaticBoxes(
            inner,
            self._locate,
            self._boxes_in,
            self._new_trial_after_s,
            wrist_first=self._wrist_first,
            wrist_tracker=self._tracker,
            wrist_max_age_s=self._wrist_max_age_s,
            sim=self._sim,
            nameless=self._nameless,
        )

    def infer(self, obs: dict) -> dict:
        prompt = obs.get("prompt", "")
        if (question := box_question(prompt)) is None:
            return self._policy.infer(obs)
        if self._sim:
            first = not sim_same_trial(prompt, self._prompt, self._last_command, obs["observation.state"])
        else:
            first = prompt != self._prompt or time.monotonic() - self._last > self._new_trial_after_s
        if first:
            if self._tracker:
                self._tracker.stop()
            images = {cam: np.asarray(obs[f"observation.images.{cam}"]) for cam in CAMERAS.values()}
            found = self._locate(images, *question)
            self._boxes = {cam: found[cam] for cam in self._cameras if found.get(cam)}
            self._sizes = {cam: (im.shape[1], im.shape[0]) for cam, im in images.items()}
            self._prompt = prompt
            if self._tracker and (seen := {cam: box for cam, box in found.items() if box}):
                self._tracker.start(images, seen)
            logging.info("New trial %r: boxes %s", prompt, self._boxes)
        boxes = {cam: box for cam, box in self._boxes.items() if first or cam in STATIC_BOX_CAMERAS}
        if self._tracker and not first:
            box, age = self._tracker.latest()
            if box is not None and age <= self._wrist_max_age_s:
                boxes[WRIST_CAMERA] = box
        obs = dict(obs)
        if self._nameless:
            obs["prompt"] = nameless_prompt(prompt)
        if self._boxes_in == "text":
            from autolabel_prompts import with_boxes

            obs["prompt"] = with_boxes(obs["prompt"], boxes, self._sizes)
        else:
            obs["target_boxes"] = boxes
        try:
            out = self._policy.infer(obs)
        finally:
            self._last = time.monotonic()
        self._last_command = held_last_step(out["actions"])
        return out
