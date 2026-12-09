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
    carries the state with actions, not language. With tasks, a share of the frames instead teach the backbone to
    ground objects (TASKS), the skill's target and the inventory moments of inventory.jsonl beside the labels.
    It is a repack transform, so it never runs at serving time.

    autolabel_prompts (rena-autolabel/packages/autolabel-prompts) and rena_task_grammar must be importable."""

    labels_path: str
    state_dropout: float = 0.0
    boxes_in: Literal["text", "image", "none"] = "text"
    # Fixes each frame's draw, for evaluations that must give every model the same prompts.
    seed: int | None = None
    annotate: bool = False
    state_in_prompt: bool = False
    # Each grounding task's (TASKS) share of the frames, drawn once per frame; a frame its task does not fit, or a
    # stage-only one, keeps its prompt. Needs annotate.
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

    def __post_init__(self):
        if unknown := set(self.tasks) - set(TASKS):
            raise ValueError(f"unknown tasks {sorted(unknown)}: {sorted(TASKS)}")
        if sum(self.tasks.values()) > 1:
            raise ValueError(f"task shares {dict(self.tasks)} add up to more than 1")
        if self.tasks and not self.annotate:
            raise ValueError("the grounding tasks teach the backbone's language targets: they need annotate")
        if self.tasks.get("overlay") and self.boxes_in != "image":
            raise ValueError("overlay draws its boxes on the images: it needs boxes_in 'image'")

    @functools.cached_property
    def _records(self) -> dict[int, dict]:
        lines = pathlib.Path(self.labels_path).read_text().splitlines()
        return {(rec := json.loads(line))["episode_index"]: rec for line in lines}

    @functools.cached_property
    def _inventory(self) -> dict[int, list[dict]]:
        """Each episode's inventory moments (scripts/prepare_rena_inventory.py), from inventory.jsonl beside the labels;
        none when it is missing, unless a task that only grounds inventory moments is asked for."""
        path = pathlib.Path(self.labels_path).with_name("inventory.jsonl")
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
        other_skill = False
        if (rec := self._records.get(episode)) is not None:
            commanded, other_skill = self._as_commanded(rec, frame, rng)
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

    def _task(self, rec: dict, frame: int, rng: np.random.Generator) -> dict:
        """The frame as the grounding task drawn for it: a language target alone, with the state left out of the
        prompt; {} where none is drawn or the one drawn does not fit the frame."""
        draw = rng.random()
        for name, share in self.tasks.items():
            if draw < share:
                moments = self._inventory.get(rec["episode_index"], [])
                built = TASKS[name](rec, moments, frame, rng, self.mix)
                return built and built | {"language_only": True, "drop_state": True}
            draw -= share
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


# Frames either side of an inventory moment (0.5 fps) whose boxes still stand for where its object is.
NEAR_MOMENT = 6
# A swap target is asked for only this early in the pick, before the gripper closes in on the pick object.
SWAP_BEFORE = 0.4


def _near(moments: list[dict], frame: int) -> list[dict]:
    return [m for m in moments if abs(m["frame"] - frame) <= NEAR_MOMENT]


def _iou(a: list[float], b: list[float]) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0.0) * max(h, 0.0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlay_task(rec: dict, moments: list[dict], frame: int, rng: np.random.Generator, mix: "Mix") -> dict:
    """An object outlined on one or two cameras that see it, OVERLAY_PROMPT, and as the target its clean box on every
    camera that sees it, then its name: "Right: <loc..>x4 Wrist: <loc..>x4; white plush lamb toy". The object is the
    skill's target (its deploy copy outlined as often as box prompts show it, named by argus or the instruction as
    often as annotations are) or, half the time where there is one, an inventory moment near the frame (its box
    jittered as often); {} where neither is seen."""
    from autolabel_prompts import class_names
    from autolabel_prompts import skill_at

    sk = skill_at(rec, frame)
    clean = skill_boxes(sk, frame) if sk is not None else {}
    near = _near(moments, frame)
    if near and (not clean or rng.random() < 0.5):
        moment = near[rng.integers(len(near))]
        clean, name = moment["boxes"], moment["name"]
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
        "annotation": f"{views(clean, rec['image_sizes'])}; {name}",
    }


def swap_task(rec: dict, moments: list[dict], frame: int, rng: np.random.Generator, mix: "Mix") -> dict:
    """Early in the pick, near an inventory moment, the pick skill's prompt for another graspable object there, and
    its box on each camera as the target, as a robot asked for the other object would have to find it; {} elsewhere,
    and where the other object's box overlaps the pick target's on a camera (IoU over a half: the same object named
    otherwise)."""
    from autolabel_prompts import skill_text

    pick = next((sk for sk in rec["skills"] if sk["name"] == "pick"), None)
    if pick is None or not pick["start"] <= frame < pick["start"] + SWAP_BEFORE * (pick["done"] - pick["start"]):
        return {}
    target = skill_boxes(pick, frame)
    others = [
        m
        for m in _near(moments, frame)
        if m["graspable"]
        and m["name"].lower() != pick["object"].lower()
        and all(_iou(m["boxes"][c], target[c]) <= 0.5 for c in m["boxes"].keys() & target.keys())
    ]
    if not others:
        return {}
    other = others[rng.integers(len(others))]
    return {
        "prompt": skill_text({"name": "pick", "object": other["name"]}),
        "target_boxes": {},
        "annotation": views(other["boxes"], rec["image_sizes"]),
    }


def detect_task(rec: dict, moments: list[dict], frame: int, rng: np.random.Generator, mix: "Mix") -> dict:
    """Near an inventory moment, "detect <name>" for one of its objects and its box on each camera as the target;
    {} elsewhere."""
    near = _near(moments, frame)
    if not near:
        return {}
    moment = near[rng.integers(len(near))]
    return {
        "prompt": f"detect {moment['name']}",
        "target_boxes": {},
        "annotation": views(moment["boxes"], rec["image_sizes"]),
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
