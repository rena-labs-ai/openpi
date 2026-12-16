"""Rena (renav2: one 6-joint arm with a parallel gripper on a mobile base, three cameras) for pi0.5.

Inputs, keyed as the dataset and rena_vla_client's RenaV2InferenceClient both key them:
- observation.images.image_0 (right base camera, 480x640), .image_1 (wrist, 480x640), .image_2 (left base camera,
  640x480), RGB
- observation.state: [7], the six arm joints (rad) then the gripper
- observation.prev_action: [7], the joint targets commanded the step before (CommandAnchor adds it)
- prompt
- target_boxes: optional {camera: [x0, y0, x1, y1]} as fractions of that camera's image, the target outlined in
  magenta on each camera that sees it (StaticBoxes adds them)

The cameras fill pi0.5's three slots as rena-training's renav2 does: image_0 the base slot, the wrist the left wrist
slot, image_2 the right wrist slot.

Outputs: actions [action_horizon, 7], and with the stage head's logits, stage_probs over STAGES and task_stage, their
argmax, as rena-training's serving returns them.
"""

from collections.abc import Callable
import dataclasses
import logging
import re
import threading
import time
from typing import Protocol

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
        if "prompt" in data:
            inputs["prompt"] = data["prompt"]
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

    A request with stage_only, a stage reading the client takes while a chunk plays, gets the measured joints and
    leaves the last command and the clock as they were.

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

    def for_connection(self, client: str | None = None) -> "CommandAnchor":
        """This anchor for one connection, with its own last command: clients sharing one would anchor on each other's.
        The client's address doesn't matter to it: a reconnect starts from the measured joints."""
        return CommandAnchor(self._policy, self._fps, self._late_s, sim=self._sim)

    def infer(self, obs: dict) -> dict:
        if obs.get("stage_only"):
            # a stage reading while a chunk plays: its actions are dropped, so the next request still follows the chunk
            return self._policy.infer(
                {**obs, "observation.prev_action": np.asarray(obs["observation.state"], np.float32)}
            )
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
    """A pick or place skill prompt as training's nameless box prompts put it: the box names the target, so "pick X" is
    "pick object" and "place X in Y" is "place X in container"."""
    from rena_task_grammar import compose

    if m := _PLACE.match(prompt):
        return compose("place", m["obj"], "container")
    return compose("pick", "object")


def renamed_prompt(prompt: str, name: str) -> str:
    """A pick or place skill prompt with its boxed target, the object of a pick or the container of a place, called
    by `name`."""
    if m := _PLACE.match(prompt):
        return f"place {m['obj']} {m['prep']} {name}"
    return f"pick {name}"


class WristSource(Protocol):
    """Where the wrist box comes from after a trial's first request (wrist_tracker.WristTracker through a TrackerClient):
    start() gives it that request's frames and Gemini's box in each camera that sees the target, latest() is its newest
    wrist box with its age in s."""

    def start(self, frames: dict[str, np.ndarray], boxes: dict[str, list[float]]) -> None: ...

    def stop(self) -> None: ...

    def latest(self) -> tuple[list[float] | None, float]: ...


@dataclasses.dataclass
class _Trial:
    """One robot's trial on one served id: what `locate` answered for its first request."""

    prompt: str
    boxes: dict[str, list[float]] = dataclasses.field(default_factory=dict)
    name: str | None = None
    # Until a request of it is answered, a retry carries the first request's frame, so the wrist box still fits it.
    answered: bool = False
    failed: bool = False
    last: float = dataclasses.field(default_factory=time.monotonic)
    located: threading.Event = dataclasses.field(default_factory=threading.Event)


class _Trials:
    """Each robot's latest trial on one served id, by (client, prompt), shared by its connections: a robot whose
    request timed out while Gemini answered sends it again on a new connection, which continues that trial, waiting
    for the answer in flight, instead of asking Gemini again.

    shortcut: a client is its address, so two robots behind one NAT starting the same id and prompt while the first
    one's Gemini answer is in flight share a trial; key it by a task id once rena_vla's client sends one."""

    def __init__(self, reuse_s: float):
        self._reuse_s = reuse_s
        self._lock = threading.Lock()
        self._by_key: dict[tuple[str, str], _Trial] = {}

    def trial_for(self, client: str | None, prompt: str, *, reuse: bool) -> tuple[_Trial, bool]:
        """(the trial, whether it is new and so needs locating)."""
        now = time.monotonic()
        with self._lock:
            self._by_key = {k: t for k, t in self._by_key.items() if self._joinable(t, now)}
            if reuse and (trial := self._by_key.get((client, prompt))) is not None:
                return trial, False
            trial = _Trial(prompt)
            if client is not None:
                self._by_key[client, prompt] = trial
            return trial, True

    def _joinable(self, trial: _Trial, now: float) -> bool:
        if trial.failed or trial.answered:
            return False
        return not trial.located.is_set() or now - trial.last <= self._reuse_s


# Set on a request StaticBoxes.prepare has seen, so its infer doesn't start the request's trial a second time.
_PREPARED = "_static_boxes_prepared"


class StaticBoxes(_base_policy.BasePolicy):
    """A rena policy whose pick and place skill prompts get the target's box on the base cameras, outlined on the images
    by RenaInputs, as training's box prompts gave it. The boxes come from `locate` (images by camera, command, what ->
    box or None by camera) once per trial, on its first request, and stay for the rest of it. With wrist_first, that
    first request also gets the wrist camera's box: it is found on the very frame the policy sees, and training's boxes
    were up to 2 s old, while the next request comes a chunk (2 s) later with the arm moved. With a wrist_tracker, later
    requests get the tracker's newest wrist box, while it is no older than training's were (wrist_max_age_s). A trial
    starts when the prompt changes or after a pause in requests longer than `new_trial_after_s`, or with sim when the
    arm has been reset (sim_same_trial: a simulator's requests come at its own pace); other prompts pass through. With
    nameless, the policy gets the prompt without the target's name (nameless_prompt), as a third of training's box
    prompts were; the locate still gets it. With named, the locate also names what it boxed, answering the boxes and the
    name or None, and the trial's prompt calls the target by that name (renamed_prompt), as the sim's name_box prompts
    did.

    A connection's first request off sim may be a request sent again after the client gave up waiting for Gemini: it
    continues its client's trial with that prompt from the last `reconnect_s` (_Trials), waiting for the answer in
    flight, instead of asking Gemini again. The server calls prepare, which starts trials and waits for Gemini, apart
    from its one inference thread; infer calls it itself on a request that hasn't been through it."""

    def __init__(
        self,
        policy: _base_policy.BasePolicy,
        locate: Callable[[dict[str, np.ndarray], str, str], dict[str, list[float] | None]],
        new_trial_after_s: float = 5.0,
        *,
        wrist_first: bool = False,
        wrist_tracker: WristSource | None = None,
        wrist_max_age_s: float = 2.0,
        sim: bool = False,
        nameless: bool = False,
        named: bool = False,
        reconnect_s: float = 30.0,
        client: str | None = None,
        trials: _Trials | None = None,
    ):
        self._policy, self._locate, self._sim = policy, locate, sim
        self._nameless, self._named = nameless, named
        self._new_trial_after_s = new_trial_after_s
        self._tracker, self._wrist_max_age_s = wrist_tracker, wrist_max_age_s
        wrist = wrist_first or wrist_tracker is not None
        self._wrist_first = wrist_first
        self._cameras = (*STATIC_BOX_CAMERAS, WRIST_CAMERA) if wrist else STATIC_BOX_CAMERAS
        self._reconnect_s, self._client = reconnect_s, client
        self._trials = trials if trials is not None else _Trials(reconnect_s)
        self._trial: _Trial | None = None
        self._last = -np.inf
        self._last_command: np.ndarray | None = None

    @property
    def metadata(self) -> dict:
        return self._policy.metadata

    def for_connection(self, client: str | None = None) -> "StaticBoxes":
        """These boxes for one connection of `client`, with its own trial: clients sharing one would take each other's
        boxes, or start a trial, and its Gemini call, on nearly every request. The wrist tracker and the trials by
        client stay shared."""
        inner = self._policy.for_connection(client) if hasattr(self._policy, "for_connection") else self._policy
        return StaticBoxes(
            inner,
            self._locate,
            self._new_trial_after_s,
            wrist_first=self._wrist_first,
            wrist_tracker=self._tracker,
            wrist_max_age_s=self._wrist_max_age_s,
            sim=self._sim,
            nameless=self._nameless,
            named=self._named,
            reconnect_s=self._reconnect_s,
            client=client,
            trials=self._trials,
        )

    def prepare(self, obs: dict) -> dict:
        """The request with its trial started, if it starts one: located, or continued from its client's last."""
        obs = {**obs, _PREPARED: True}
        prompt = obs.get("prompt", "")
        if (question := box_question(prompt)) is None:
            return obs
        previous = self._trial.prompt if self._trial else None
        if self._sim:
            new = not sim_same_trial(prompt, previous, self._last_command, obs["observation.state"])
        else:
            new = prompt != previous or time.monotonic() - self._last > self._new_trial_after_s
        if new:
            reuse = self._trial is None and not self._sim
            self._trial, start = self._trials.trial_for(self._client, prompt, reuse=reuse)
            if not start:
                self._trial.located.wait()
                if self._trial.failed:
                    self._trial, start = self._trials.trial_for(self._client, prompt, reuse=False)
                else:
                    logging.info("Trial %r continued on a new connection of %s", prompt, self._client)
            if start:
                self._start(self._trial, obs, question)
        return obs

    def _start(self, trial: _Trial, obs: dict, question: tuple[str, str]) -> None:
        try:
            if self._tracker:
                self._tracker.stop()
            images = {cam: np.asarray(obs[f"observation.images.{cam}"]) for cam in CAMERAS.values()}
            found, name = self._locate(images, *question) if self._named else (self._locate(images, *question), None)
            trial.boxes = {cam: found[cam] for cam in self._cameras if found.get(cam)}
            seen = {cam: box for cam, box in found.items() if box}
            trial.name = name if seen else None
            if self._tracker and seen:
                self._tracker.start(images, seen)
            logging.info("New trial %r: boxes %s, named %r", trial.prompt, trial.boxes, trial.name)
        except BaseException:
            trial.failed = True
            raise
        finally:
            trial.last = time.monotonic()
            trial.located.set()

    def infer(self, obs: dict) -> dict:
        if not obs.get(_PREPARED):
            obs = self.prepare(obs)
        obs = {k: v for k, v in obs.items() if k != _PREPARED}
        prompt = obs.get("prompt", "")
        if box_question(prompt) is None:
            return self._policy.infer(obs)
        trial = self._trial
        first = not trial.answered
        boxes = {cam: box for cam, box in trial.boxes.items() if first or cam in STATIC_BOX_CAMERAS}
        if self._tracker and not first:
            box, age = self._tracker.latest()
            if box is not None and age <= self._wrist_max_age_s:
                boxes[WRIST_CAMERA] = box
        if self._nameless:
            obs["prompt"] = nameless_prompt(prompt)
        elif trial.name:
            obs["prompt"] = renamed_prompt(prompt, trial.name)
        obs["target_boxes"] = boxes
        try:
            out = self._policy.infer(obs)
        finally:
            self._last = time.monotonic()
        trial.answered, trial.last = True, self._last
        self._last_command = held_last_step(out["actions"])
        return out
