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

from collections.abc import Mapping
import dataclasses
import functools
import json
import pathlib
import re
from typing import TYPE_CHECKING, Literal

import einops
import numpy as np

from openpi import transforms

if TYPE_CHECKING:
    from autolabel_prompts import Mix

CAMERAS = {"base_0_rgb": "image_0", "left_wrist_0_rgb": "image_1", "right_wrist_0_rgb": "image_2"}


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


# The prompt of an identification sample: the target's box is drawn on the images and the backbone names what is in it.
IDENTIFY_PROMPT = "identify the boxed object"
# The prompt of an overlay sample: an object's box is drawn on some of the images and the backbone locates it on every
# image and names it.
OVERLAY_PROMPT = "detect the outlined object"


def views(boxes: dict[str, list[float]], sizes: dict, cameras=None) -> str:
    """Each camera's box (x0, y0, x1, y1 as fractions of its (width, height) image in sizes) as "<name>: <loc..>x4",
    in the order of cameras, (name, key) pairs (autolabel_prompts.CAMS: "Right: <loc..>x4 Left: ... Wrist: ..."), for
    each that has a box."""
    from autolabel_prompts import CAMS
    from autolabel_prompts import Mix
    from autolabel_prompts import loc_box

    return " ".join(f"{name}: {loc_box(boxes[k], sizes[k], Mix.input_px)}" for name, k in cameras or CAMS if k in boxes)


def jitter(box: list[float], rng: np.random.Generator, amount: float = 0.1) -> list[float]:
    """The box with its centre moved and its sides scaled by up to `amount` of its size, inside the image, as a
    grounder's box is off the clean one."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2 + rng.uniform(-amount, amount) * w, (y0 + y1) / 2 + rng.uniform(-amount, amount) * h
    w, h = w * (1 + rng.uniform(-amount, amount)), h * (1 + rng.uniform(-amount, amount))
    return [float(np.clip(v, 0.0, 1.0)) for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)]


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
            # AutolabelPrompt's stage-only frames train the stage head alone, its identification frames the language
            # target alone: neither prompt is the task these actions carry out
            inputs["action_loss_mask"] = np.bool_(not (data.get("stage_only") or data.get("identify_only")))
            inputs["stage_loss_mask"] = np.bool_(not data.get("identify_only"))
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


def skill_boxes(sk: dict, frame: int, copy: str = "track") -> dict[str, list[float]]:
    """The skill target's box on each camera that sees it at the frame, from the clean track or the deploy copy."""
    from autolabel_prompts import boxes_at

    return {cam: label["box"] for cam, label in boxes_at(sk, frame, copy).items() if label}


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
    from autolabel_prompts import skill_at
    from autolabel_prompts import skill_text

    if (sk := skill_at(rec, frame)) is None:
        return ""
    parts = []
    if boxes and (seen := views(skill_boxes(sk, frame), rec["image_sizes"])):
        parts.append(seen)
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
    # Of the frames that learn an annotation, the share that instead show the skill target's boxes drawn on every camera
    # that sees it, ask IDENTIFY_PROMPT, and learn the target's name alone.
    identify: float = 0.0
    # Of the frames a pick-and-place recording holds its object on (pick done, place not), the share prompted with the
    # pick skill, as a robot asked to pick is until it stops, that train the stage head alone: picked_placing.
    pick_when_holding: float = 0.0
    # The shares of task, skill and box prompts and how they name the target; autolabel_prompts.Mix() when None.
    prompt_mix: "Mix | None" = None
    # Each camera's chance of having its box left out of a box prompt, as a grounder misses the target on some
    # cameras; at least one camera keeps its box.
    box_dropout: Mapping[str, float] = dataclasses.field(default_factory=dict)

    @functools.cached_property
    def _records(self) -> dict[int, dict]:
        lines = pathlib.Path(self.labels_path).read_text().splitlines()
        return {(rec := json.loads(line))["episode_index"]: rec for line in lines}

    @property
    def mix(self) -> "Mix":
        from autolabel_prompts import Mix

        mix = self.prompt_mix or Mix()
        return dataclasses.replace(mix, skill=mix.skill + mix.boxes, boxes=0.0) if self.boxes_in == "none" else mix

    def _dropped(self, boxes: dict[str, list[float]], rng: np.random.Generator) -> dict[str, list[float]]:
        """The boxes less those box_dropout leaves out, or one camera's, drawn evenly, where it would leave none."""
        if not boxes or not self.box_dropout:
            return boxes
        kept = {c: b for c, b in boxes.items() if rng.random() >= self.box_dropout.get(c, 0.0)}
        if kept:
            return kept
        cam = list(boxes)[rng.integers(len(boxes))]
        return {cam: boxes[cam]}

    def __call__(self, data: dict) -> dict:
        from autolabel_prompts import sample
        from autolabel_prompts import with_boxes

        data = dict(data)
        episode, frame = int(data.pop("episode_index")), int(data.pop("frame_index"))
        # fresh entropy by default: DataLoader workers share numpy's global seed
        rng = np.random.default_rng(None if self.seed is None else (self.seed, episode, frame))
        if (rec := self._records.get(episode)) is not None:
            text, boxes = sample(rec, frame, rng, self.mix)
            boxes = self._dropped(boxes, rng)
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
        # drawn after the prompt's, the annotation's and the state's, so those stay as they were
        if rec is not None and self.pick_when_holding and rng.random() < self.pick_when_holding:
            data |= self._picking_while_holding(rec, frame, rng)
        if (
            rec is not None
            and self.identify
            and data.get("annotation")
            and not data.get("stage_only")
            and rng.random() < self.identify
        ):
            data |= self._identification(rec, frame, rng)
        return data

    def _picking_while_holding(self, rec: dict, frame: int, rng: np.random.Generator) -> dict:
        """The pick skill's prompt on a frame its recording holds the object on, with the boxes a robot asked to pick
        is shown (the object where it lay, as boxes_in draws them) as often as box prompts carry them; {} elsewhere."""
        from autolabel_prompts import CAMS
        from autolabel_prompts import boxes_at
        from autolabel_prompts import class_names
        from autolabel_prompts import skill_text
        from autolabel_prompts import with_boxes

        by = {sk["name"]: sk for sk in rec["skills"]}
        pick, place = by.get("pick"), by.get("place")
        if pick is None or place is None or not pick["done"] <= frame < place["done"]:
            return {}
        names = class_names(rec) if rng.random() < self.mix.class_names else None
        text = skill_text(pick, names=names)
        labels = boxes_at(pick, pick["start"], "deploy") if rng.random() < self.mix.boxes else {}
        boxes = self._dropped({c: b["box"] for _, c in CAMS if (b := labels.get(c))}, rng)
        out = {"stage_only": True} | ({"annotation": ""} if self.annotate else {})
        if self.boxes_in == "text":
            return out | {"prompt": with_boxes(text, boxes, rec["image_sizes"], self.mix.input_px)}
        return out | {"prompt": text, "target_boxes": boxes}

    def _identification(self, rec: dict, frame: int, rng: np.random.Generator) -> dict:
        """The skill target's clean-track boxes drawn on (or written into) the frame, IDENTIFY_PROMPT, and its name as
        the annotation, the instruction's or argus's as often as the annotations use either; {} where no camera sees
        it."""
        from autolabel_prompts import CAMS
        from autolabel_prompts import boxes_at
        from autolabel_prompts import class_names
        from autolabel_prompts import skill_at
        from autolabel_prompts import with_boxes

        sk = skill_at(rec, frame)
        labels = boxes_at(sk, frame, "track") if sk is not None else {}
        boxes = {c: b["box"] for _, c in CAMS if (b := labels.get(c))}
        if not boxes:
            return {}
        key = "object" if sk["name"] == "pick" else "container"
        names = class_names(rec) if rng.random() < self.mix.class_names else {}
        out = {"identify_only": True, "annotation": names.get(key, sk.get(key))}
        if self.boxes_in == "text":
            return out | {"prompt": with_boxes(IDENTIFY_PROMPT, boxes, rec["image_sizes"], self.mix.input_px)}
        return out | {"prompt": IDENTIFY_PROMPT, "target_boxes": boxes}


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
