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

from collections.abc import Callable, Mapping
import dataclasses
import functools
import json
import logging
import pathlib
import re
import threading
import time
from typing import TYPE_CHECKING, Literal, Protocol

import einops
import numpy as np
from openpi_client import base_policy as _base_policy

from openpi import transforms
from openpi.models import tokenizer as _tokenizer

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


# The prompt of an overlay sample: an object's box is drawn on some of the images and the backbone locates it on every
# image and names it.
OVERLAY_PROMPT = "detect the outlined object"


# Every camera name a multi-view target writes, in the order it writes them, on every robot: fixed cameras before
# wrist cameras, right before left. Rena names Right, Left, Wrist; the Pantheon sets Scene, Right wrist, Left wrist.
VIEW_ORDER = ("Scene", "Right", "Left", "Wrist", "Right wrist", "Left wrist")
# The order a target describes a robot's two arms (or a person's two hands) in: right before left, as VIEW_ORDER.
ARM_ORDER = ("right", "left")


def arms_in_order(target: str) -> str:
    """A target that describes each arm ("left gripper reach: mug; right gripper grasp: cup") with its arms in
    ARM_ORDER; any other target as it is."""
    parts = target.split("; ")
    arm = lambda part: part.split(" ", 1)[0]  # noqa: E731
    if len(parts) != 2 or sorted(map(arm, parts)) != sorted(ARM_ORDER):
        return target
    return "; ".join(sorted(parts, key=lambda part: ARM_ORDER.index(arm(part))))


def views(boxes: dict[str, list[float]], sizes: dict, cameras=None, absent=()) -> str:
    """Every one of cameras, (name, key) pairs (rena's autolabel_prompts.CAMS by default), in VIEW_ORDER: "<name>:
    <loc..>x4" where boxes has its box (x0, y0, x1, y1 as fractions of its (width, height) image in sizes), "<name>:
    none" where absent says the object is not on it, and where no label says either, " none" as a span the target loss
    leaves out (tokenizer.NO_LOSS_START), so the target keeps its form without teaching that the camera misses the
    object: "Right: <loc..>x4 Left: none Wrist:⟦ none⟧", "Scene: <loc..>x4 Right wrist: ... Left wrist: ..."; "" without
    a box."""
    from autolabel_prompts import CAMS
    from autolabel_prompts import Mix
    from autolabel_prompts import loc_box

    if not boxes:
        return ""

    def value(k: str) -> str:
        if k in boxes:
            return f" {loc_box(boxes[k], sizes[k], Mix.input_px)}"
        if k in absent:
            return " none"
        return f"{_tokenizer.NO_LOSS_START} none{_tokenizer.NO_LOSS_END}"

    ordered = sorted(cameras or CAMS, key=lambda camera: VIEW_ORDER.index(camera[0]))
    return " ".join(f"{name}:{value(k)}" for name, k in ordered)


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
        if "observation.prompt_state" in data:
            inputs["prompt_state"] = np.asarray(data["observation.prompt_state"], dtype=np.float32)
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
            # AutolabelPrompt's stage-only frames train the stage head alone, its grounding tasks the language target
            # alone: neither prompt is the task these actions carry out
            inputs["action_loss_mask"] = np.bool_(not (data.get("stage_only") or data.get("language_only")))
            inputs["stage_loss_mask"] = np.bool_(not data.get("language_only"))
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


def held_at(sk: dict, frame: int) -> dict:
    """The skill with each camera's label in its clean track and its deploy copy those at the frame, on every frame."""
    from autolabel_prompts import boxes_at

    return sk | {
        copy: {c: {"frames": [frame], "labels": [label]} for c, label in boxes_at(sk, frame, copy).items()}
        for copy in ("track", "deploy")
    }


def without_parentheticals(text: str) -> str:
    """argus's text without the parentheticals it tells like objects apart with ("(left)"), as commands drop them."""
    return re.sub(r"\s*\(.*?\)", "", text)


def annotation(
    rec: dict, frame: int, *, boxes: bool, names: dict[str, str] | None = None, prompt: str | None = None
) -> str:
    """A frame's annotation for the backbone's language targets, from its rena-autolabel labels. Located first, as
    pi0.5 and PaliGemma's detection put it: with boxes, the skill target's box on each camera that sees it from the
    clean track, as PaliGemma <loc> tokens over the padded square input, and the other cameras left out of the loss
    (views). Then the skill phrased as argus phrases its commands, which pi05_base already predicts better than the task
    grammar's terse form, with argus's names or the instruction's where `names` gives them
    (autolabel_prompts.class_names). Then the phase of argus's timeline the frame is in, where the labels carry the
    timeline. The skill is left out when `prompt` already states it with these names or more specific ones, so the
    target never asks for a copy of the prompt:

        Right: <loc..>x4 Left:⟦ none⟧ Wrist: <loc..>x4; pick up the white plush lamb toy; lower and release: teal plush
        toy, into the bin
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
    carries the state with actions, not language. With tasks, a share of the frames instead teach the backbone to
    ground objects (TASKS), the skill's target and the inventory moments of inventory.jsonl beside the labels, rare
    objects more often (_task).
    It is a repack transform, so it never runs at serving time.

    autolabel_prompts (rena-autolabel/packages/autolabel-prompts) and rena_task_grammar must be importable."""

    labels_path: str
    # The inventory moments' file beside the labels (scripts/prepare_rena_inventory.py --out).
    inventory: str = "inventory.jsonl"
    state_dropout: float = 0.0
    boxes_in: Literal["text", "image", "none"] = "text"
    # Fixes each frame's draw, for evaluations that must give every model the same prompts.
    seed: int | None = None
    annotate: bool = False
    state_in_prompt: bool = False
    # Each grounding task's (TASKS) chance on a frame it fits, swap's and detect's scaled by the frame's category weight
    # (_task); a frame no task is drawn for, or a stage-only one, keeps its prompt. Needs annotate.
    tasks: Mapping[str, float] = dataclasses.field(default_factory=dict)
    # Of the frames a pick-and-place recording holds its object on (pick done, place not), the share prompted with the
    # pick skill, as a robot asked to pick is until it stops, that train the stage head alone: picked_placing.
    pick_when_holding: float = 0.0
    # The shares of task, skill and box prompts and how they name the target; autolabel_prompts.Mix() when None.
    prompt_mix: "Mix | None" = None
    # Each camera's chance of having its box left out of a box prompt, as a grounder misses the target on some
    # cameras; at least one camera keeps its box.
    box_dropout: Mapping[str, float] = dataclasses.field(default_factory=dict)
    # When a box prompt's boxes were seen: "requery" up to the mix's requery_s before the frame, as a policy that
    # re-points every few seconds sends them; "sticky" when the skill's command was issued, as the deployed grounder
    # points once per command and serving keeps that box (the pick's start, the place's start or its overlap's).
    box_timing: Literal["requery", "sticky"] = "requery"
    # Seconds before and after a pick-and-place recording's pick done in which a skill or box prompt is the pick or the
    # place skill alike, both training actions and stage, as a robot may be told to place a little early or late.
    # Frames prompted with the skill the scene is not in get no annotation, as it describes the scene's skill.
    overlap_s: tuple[float, float] = (0.0, 0.0)
    # A pick-and-place recording's pick prompt as production's pick episode has it, an episode cut pick_tail_s after
    # pick done: the pick and the place prompt drawn alike in that tail, and every pick-prompted action chunk holding
    # the tail's last action from there on, as LeRobot pads an episode's chunks with its last action.
    pick_tail_s: float = 0.0
    # The steps of the action sequence before the frame (DataConfig.action_lookback).
    action_lookback: int = 0

    def __post_init__(self):
        if unknown := set(self.tasks) - set(TASKS):
            raise ValueError(f"unknown tasks {sorted(unknown)}: {sorted(TASKS)}")
        if sum(self.tasks.values()) > 1:
            raise ValueError(f"task shares {dict(self.tasks)} add up to more than 1")
        if self.tasks and not self.annotate:
            raise ValueError("the grounding tasks teach the backbone's language targets: they need annotate")
        if self.tasks.get("overlay") and self.boxes_in != "image":
            raise ValueError("overlay draws its boxes on the images: it needs boxes_in 'image'")
        if self.pick_tail_s and any(self.overlap_s):
            raise ValueError("pick_tail_s and overlap_s both move the place skill's start: set one")

    @functools.cached_property
    def _records(self) -> dict[int, dict]:
        lines = pathlib.Path(self.labels_path).read_text().splitlines()
        return {(rec := json.loads(line))["episode_index"]: rec for line in lines}

    @functools.cached_property
    def _inventory(self) -> dict[int, list[dict]]:
        """Each episode's inventory moments (scripts/prepare_rena_inventory.py), from the inventory file beside the
        labels; none when it is missing, unless a task that only grounds inventory moments is asked for."""
        path = pathlib.Path(self.labels_path).with_name(self.inventory)
        if not path.exists():
            if self.tasks.get("swap") or self.tasks.get("detect"):
                raise FileNotFoundError(f"{path}: swap and detect need it (scripts/prepare_rena_inventory.py)")
            return {}
        return {(line := json.loads(text))["episode_index"]: line["moments"] for text in path.read_text().splitlines()}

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
        pick_tail, other_skill = None, False
        if (rec := self._records.get(episode)) is not None:
            commanded, other_skill = self._as_commanded(rec, frame, rng)
            commanded, pick_tail, pick_in_tail = self._in_pick_tail(commanded, frame, rng)
            other_skill = other_skill or pick_in_tail
            text, boxes = sample(commanded, frame, rng, self.mix)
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
                "" if rec is None or other_skill else annotation(rec, frame, boxes=not boxes, names=names, prompt=text)
            )
        data["drop_state"] = bool(rng.random() < self.state_dropout)
        if self.annotate and self.state_in_prompt and not data["drop_state"]:
            data["annotation"] = ""
        # drawn after the prompt's, the annotation's and the state's, so those stay as they were
        if pick_tail is not None and "actions" in data and _picking(commanded, frame, text):
            data["actions"] = _held_after(data["actions"], frame - self.action_lookback, pick_tail.stop - 1)
        if rec is not None and self.pick_when_holding and rng.random() < self.pick_when_holding:
            data |= self._picking_while_holding(rec, frame, rng)
        if rec is not None and self.tasks and not data.get("stage_only"):
            data |= self._task(rec, frame, rng)
        return data

    def overlap(self, rec: dict) -> range:
        """The frames of a pick-and-place recording, overlap_s around its pick done, whose skill or box prompt is the
        pick or the place skill alike; none in other recordings."""
        by = {sk["name"]: sk for sk in rec["skills"]}
        pick, place = by.get("pick"), by.get("place")
        if pick is None or place is None or not any(self.overlap_s):
            return range(0)
        before, after = (round(s * rec["fps"]) for s in self.overlap_s)
        return range(max(pick["start"], pick["done"] - before), pick["done"] + after)

    def _as_commanded(self, rec: dict, frame: int, rng: np.random.Generator) -> tuple[dict, bool]:
        """The labels the frame's prompt is drawn from, and whether its skill is not the one the scene is in. With
        sticky box timing, each skill's boxes are held at its command. In the overlap, the pick or the place skill is
        drawn alike, and the place skill's start moved to put the frame in the one drawn."""
        window = self.overlap(rec)
        skills = rec["skills"]
        if self.box_timing == "sticky":
            skills = [
                held_at(sk, min(sk["start"], window.start) if sk["name"] == "place" and window else sk["start"])
                for sk in skills
            ]
        if frame not in window:
            return rec | {"skills": skills}, False
        from autolabel_prompts import skill_at

        prompted = "place" if rng.random() < 0.5 else "pick"
        if prompted == skill_at(rec, frame)["name"]:
            return rec | {"skills": skills}, False
        start = frame if prompted == "place" else frame + 1
        return rec | {"skills": [sk | {"start": start} if sk["name"] == "place" else sk for sk in skills]}, True

    def _in_pick_tail(self, rec: dict, frame: int, rng: np.random.Generator) -> tuple[dict, range | None, bool]:
        """The labels the frame's prompt is drawn from, the pick tail of a pick-and-place recording (pick done to
        pick_tail_s after it) when pick_tail_s is set, and whether the frame is in the tail drawn to be prompted with
        the pick skill, where the labels say place: then the place skill starts after it."""
        by = {sk["name"]: sk for sk in rec["skills"]}
        pick, place = by.get("pick"), by.get("place")
        if not self.pick_tail_s or pick is None or place is None:
            return rec, None, False
        tail = range(pick["done"], pick["done"] + round(self.pick_tail_s * rec["fps"]))
        if frame not in tail or rng.random() < 0.5:
            return rec, tail, False
        skills = [sk | {"start": frame + 1} if sk["name"] == "place" else sk for sk in rec["skills"]]
        return rec | {"skills": skills}, tail, True

    def _task(self, rec: dict, frame: int, rng: np.random.Generator) -> dict:
        """The frame as the grounding task drawn for it: a language target alone, with the state left out of the
        prompt; {} where none is drawn. Each task that fits the frame is drawn with its share as its chance, swap's and
        detect's times the mean weight of the inventory moments near the frame (at most FRAME_WEIGHT_CAP), so frames of
        rare objects are asked about more often; chances that add up to more than 1 are scaled down to 1."""
        moments = self._inventory.get(rec["episode_index"], [])
        built = {name: TASKS[name](rec, moments, frame, rng, self.mix) for name, share in self.tasks.items() if share}
        near = _near(moments, frame)
        scale = min(FRAME_WEIGHT_CAP, np.mean([m.get("weight", 1.0) for m in near])) if near else 1.0
        chances = {
            name: self.tasks[name] * (scale if name in ("swap", "detect") else 1.0)
            for name, task in built.items()
            if task
        }
        draw = rng.random() * max(1.0, sum(chances.values()))
        for name, chance in chances.items():
            if draw < chance:
                return built[name] | {"language_only": True, "drop_state": True}
            draw -= chance
        return {}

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


def _held_after(actions: np.ndarray, first: int, last: int) -> np.ndarray:
    """The action sequence starting at frame ``first``, its steps after frame ``last`` repeating that frame's."""
    actions = np.array(actions)
    keep = last - first + 1
    if keep < len(actions):
        actions[keep:] = actions[keep - 1]
    return actions


def _picking(rec: dict, frame: int, text: str) -> bool:
    """Whether the frame is in its pick skill and prompted to pick: a recording's own instruction may read as a pick
    ("pick plush") where its frames are placing."""
    from autolabel_prompts import skill_at
    from rena_task_grammar import FORM_PICK
    from rena_task_grammar import parse

    parts = parse(text)
    skill = skill_at(rec, frame)
    return skill is not None and skill["name"] == "pick" and parts is not None and parts.form == FORM_PICK


# Frames either side of an inventory moment (0.5 fps) whose boxes still stand for where its object is.
NEAR_MOMENT = 6
# The wrist camera moves with the arm: its box, or its absent label, stands only this close to the moment. On the pick
# tracks a wrist box 6 frames on has IoU under 0.5 with the one there 12% of the time, 3 frames on 5%.
WRIST_NEAR = 3
WRIST = "image_1"
# The most a frame's inventory moments' mean weight (scripts/prepare_rena_inventory.py) scales its swap and detect
# shares by.
FRAME_WEIGHT_CAP = 4.0


def _near(moments: list[dict], frame: int) -> list[dict]:
    """The moments near the frame, those further than WRIST_NEAR without their wrist box and absent label (left out of
    the loss), and none left without a box."""
    near = []
    for m in moments:
        if abs(m["frame"] - frame) > NEAR_MOMENT:
            continue
        kept = m
        if abs(m["frame"] - frame) > WRIST_NEAR:
            boxes = {c: b for c, b in m["boxes"].items() if c != WRIST}
            kept = m | {"boxes": boxes, "absent": [c for c in m.get("absent", ()) if c != WRIST]}
        if kept["boxes"]:
            near.append(kept)
    return near


def _weighted(moments: list[dict], rng: np.random.Generator) -> dict:
    """One of the moments, drawn in proportion to its category weight; evenly in an inventory without weights."""
    weights = np.array([m.get("weight", 1.0) for m in moments])
    return moments[rng.choice(len(moments), p=weights / weights.sum())]


def _iou(a: list[float], b: list[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0.0) * max(h, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlay_task(rec: dict, moments: list[dict], frame: int, rng: np.random.Generator, mix: "Mix") -> dict:
    """An object outlined on one or two cameras that see it, OVERLAY_PROMPT, and as the target every camera's view of
    it (views), then its name: "Right: <loc..>x4 Left: none Wrist: <loc..>x4; white plush lamb toy". The object is the
    skill's target (its deploy copy outlined as often as box prompts show it, named by argus or the instruction as
    often as annotations are) or, half the time where there is one, an inventory moment near the frame, drawn by weight
    (its box jittered as often); {} where neither is seen."""
    from autolabel_prompts import class_names
    from autolabel_prompts import skill_at

    sk = skill_at(rec, frame)
    clean = skill_boxes(sk, frame) if sk is not None else {}
    near = _near(moments, frame)
    absent = ()
    if near and (not clean or rng.random() < 0.5):
        moment = _weighted(near, rng)
        clean, name, absent = moment["boxes"], moment["name"], moment.get("absent", ())
        shown = {c: jitter(b, rng) for c, b in clean.items()} if rng.random() < mix.deploy else clean
    elif clean:
        key = "object" if sk["name"] == "pick" else "container"
        name = (class_names(rec) if rng.random() < mix.class_names else {}).get(key, sk[key])
        deploy = skill_boxes(sk, frame, "deploy") if rng.random() < mix.deploy else {}
        shown = {c: b for c, b in deploy.items() if c in clean} or clean
    else:
        return {}
    cams = sorted(shown)
    drawn = rng.choice(cams, size=min(len(cams), int(rng.integers(1, 3))), replace=False)
    return {
        "prompt": OVERLAY_PROMPT,
        "target_boxes": {str(c): shown[c] for c in drawn},
        "annotation": f"{views(clean, rec['image_sizes'], absent=absent)}; {name}",
    }


def swap_task(rec: dict, moments: list[dict], frame: int, rng: np.random.Generator, mix: "Mix") -> dict:
    """Near an inventory moment, the pick skill's prompt for a graspable object there other than the episode's own,
    drawn by weight, and every camera's view of it (views) as the target, as a robot asked for the other object would
    have to find it; {} elsewhere. The episode's own object is the one its skills name, and on a camera where the pick
    target is boxed at the frame, any box over it (IoU over a half: the same object named otherwise)."""
    from autolabel_prompts import skill_text

    own = {sk["object"].lower() for sk in rec["skills"]}
    pick = next((sk for sk in rec["skills"] if sk["name"] == "pick"), None)
    target = skill_boxes(pick, frame) if pick is not None else {}
    others = [
        m
        for m in _near(moments, frame)
        if m["graspable"]
        and m["name"].lower() not in own
        and all(_iou(m["boxes"][c], target[c]) <= 0.5 for c in m["boxes"].keys() & target.keys())
    ]
    if not others:
        return {}
    other = _weighted(others, rng)
    return {
        "prompt": skill_text({"name": "pick", "object": other["name"]}),
        "target_boxes": {},
        "annotation": views(other["boxes"], rec["image_sizes"], absent=other.get("absent", ())),
    }


def detect_task(rec: dict, moments: list[dict], frame: int, rng: np.random.Generator, mix: "Mix") -> dict:
    """Near an inventory moment, "detect <name>" for one of its objects, drawn by weight, and every camera's view of it
    (views) as the target; {} elsewhere."""
    near = _near(moments, frame)
    if not near:
        return {}
    moment = _weighted(near, rng)
    return {
        "prompt": f"detect {moment['name']}",
        "target_boxes": {},
        "annotation": views(moment["boxes"], rec["image_sizes"], absent=moment.get("absent", ())),
    }


# The robot frames' grounding tasks by name (AutolabelPrompt.tasks): each builds a frame's prompt, target_boxes and
# annotation from its labels and inventory moments, or {} where it does not fit the frame.
TASKS = {"overlay": overlay_task, "swap": swap_task, "detect": detect_task}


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
    policy's state is that command from here on, also in the outputs, where AbsoluteActions adds it back.

    measured_prompt: the prompt shows the measured joints instead (observation.prompt_state), so the policy sees where
    the arm actually is, sagging or stopped against something, while its actions stay relative to the command."""

    measured_prompt: bool = False

    def __call__(self, data: dict) -> dict:
        data = dict(data)
        prev = np.asarray(data.pop("observation.prev_action"), dtype=np.float32)
        state = np.array(data["observation.state"], dtype=np.float32)
        if self.measured_prompt:
            data["observation.prompt_state"] = state.copy()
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
    leaves the last command and the clock as they were. A client that knows its last command, as one continuing the
    chunk it plays does (Policy's rtc_previous), sends it as observation.prev_action.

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
        if "observation.prev_action" in obs:
            prev = held_last_step([obs["observation.prev_action"]])
        else:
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
    sizes: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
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
    """A rena policy whose pick and place skill prompts get the target's box on the base cameras, as training's box
    prompts gave it: <loc> tokens after the prompt (boxes_in "text") or outlines RenaInputs draws (boxes_in "image").
    The boxes come from `locate` (images by camera, command, what -> box or None by camera) once per trial, on its
    first request, and stay for the rest of it. With wrist_first, that first request also gets the wrist camera's box:
    it is found on the very frame the policy sees, and training's boxes were up to 2 s old, while the next request
    comes a chunk (2 s) later with the arm moved. With a wrist_tracker, later requests get the tracker's newest wrist
    box, while it is no older than training's were (wrist_max_age_s). A trial starts when the prompt changes or after a
    pause in requests longer than `new_trial_after_s`, or with sim when the arm has been reset (sim_same_trial: a
    simulator's requests come at its own pace); other prompts pass through. With nameless, the policy gets the prompt
    without the target's name (nameless_prompt), as a third of training's box prompts were; the locate still gets it.
    With named, the locate also names what it boxed, answering the boxes and the name or None, and the trial's prompt
    calls the target by that name (renamed_prompt), as the sim's name_box prompts did. A stage_only request, a stage
    reading taken while a chunk plays, leaves the last command as it was: the arm goes on following the chunk.

    A connection's first request off sim may be a request sent again after the client gave up waiting for Gemini: it
    continues its client's trial with that prompt from the last `reconnect_s` (_Trials), waiting for the answer in
    flight, instead of asking Gemini again. The server calls prepare, which starts trials and waits for Gemini, apart
    from its one inference thread; infer calls it itself on a request that hasn't been through it."""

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
        named: bool = False,
        reconnect_s: float = 30.0,
        client: str | None = None,
        trials: _Trials | None = None,
    ):
        self._policy, self._locate, self._boxes_in, self._sim = policy, locate, boxes_in, sim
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
            self._boxes_in,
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
            trial.sizes = {cam: (im.shape[1], im.shape[0]) for cam, im in images.items()}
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
        if self._boxes_in == "text":
            from autolabel_prompts import with_boxes

            obs["prompt"] = with_boxes(obs["prompt"], boxes, trial.sizes)
        else:
            obs["target_boxes"] = boxes
        try:
            out = self._policy.infer(obs)
        finally:
            self._last = time.monotonic()
        trial.answered, trial.last = True, self._last
        if not obs.get("stage_only"):
            self._last_command = held_last_step(out["actions"])
        return out
