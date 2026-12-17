"""Vision-language data for co-training rena's pi0.5: images with a prompt and the answer the backbone learns as its
target, mixed into the robot frames. A dataset is a folder under HF_LEROBOT_HOME holding samples.jsonl, one
{"image": path relative to the folder, "prompt": ..., "target": ...} per line, and the images; a sample shot by
several cameras names one per camera slot instead, as "images": {slot: path} (rena_policy.CAMERAS' slots). A sample
that locates one object may also give its "name" and "boxes", which let it be asked the other way round (overlay). A
set's images may be packed into <set>/images.zip (scripts/pack_vl_images.py, for clusters that cap how many files one
keeps), read from there where the image is not on disk
(scripts/prepare_vl_data.py writes them)."""

import dataclasses
import io
import json
import os
import pathlib
import re
import zipfile

import numpy as np
from PIL import Image
import torch.utils.data

from openpi import transforms
from openpi.policies import rena_policy


def open_image(path: str) -> Image.Image:
    """The image at path, or, where the set it belongs to is packed (<set>/images.zip holding images/<name>), from
    there; each process opens a set's zip once."""
    if os.path.exists(path):
        return Image.open(path)
    images_dir = os.path.dirname(path)
    archive = os.path.join(os.path.dirname(images_dir), "images.zip")
    key = (os.getpid(), archive)
    if key not in _ARCHIVES:
        _ARCHIVES[key] = zipfile.ZipFile(archive)
    return Image.open(io.BytesIO(_ARCHIVES[key].read(f"{os.path.basename(images_dir)}/{os.path.basename(path)}")))


_ARCHIVES: dict[tuple[int, str], zipfile.ZipFile] = {}


def box_fractions(target: str, size: tuple[int, int], input_px: int = 224) -> list[float]:
    """One box's <loc> tokens (y0 x0 y1 x1 over the image padded to a square, as autolabel_prompts.loc_box writes them)
    -> (x0, y0, x1, y1) fractions of the (w, h) image."""
    y0, x0, y1, x1 = ((int(b) + 0.5) / 1024 * input_px for b in re.findall(r"<loc(\d{4})>", target))
    w, h = size
    scale = input_px / max(w, h)
    pad_x, pad_y = (input_px - w * scale) / 2, (input_px - h * scale) / 2
    return [
        (x0 - pad_x) / (w * scale),
        (y0 - pad_y) / (h * scale),
        (x1 - pad_x) / (w * scale),
        (y1 - pad_y) / (h * scale),
    ]


def overlay(
    sample: dict, images: dict[str, np.ndarray], rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], str, str] | None:
    """A sample that names its object and boxes it ("name", and "boxes": {slot: [x0, y0, x1, y1] fractions}, "image"
    for the slot of a sample of one image) asked the other way round, as the robot frames' overlay task is: a jittered
    copy of the box outlined on its image (on one or two of a sample's several), OVERLAY_PROMPT, and as the target the
    clean box then the name, "<loc..>x4 <name>", or for several images each of the sample's views ({camera name:
    slot}, written in rena_policy.VIEW_ORDER, one in its "absent" slots as none and any other unboxed one left out of
    the loss: rena_policy.views) then the name, "Scene: <loc..>x4 Right wrist:⟦ none⟧ Left wrist: <loc..>x4; <name>";
    None for any other sample."""
    from autolabel_prompts import Mix
    from autolabel_prompts import loc_box

    if "name" not in sample or not sample.get("boxes"):
        return None
    boxes = {next(iter(images)) if slot == "image" else slot: box for slot, box in sample["boxes"].items()}
    drawn = rng.choice(sorted(boxes), size=min(len(boxes), int(rng.integers(1, 3))), replace=False)
    shown = images | {slot: rena_policy.draw_box(images[slot], rena_policy.jitter(boxes[slot], rng)) for slot in drawn}
    sizes = {slot: (image.shape[1], image.shape[0]) for slot, image in images.items()}
    if "views" in sample:
        views = rena_policy.views(boxes, sizes, sample["views"].items(), absent=sample.get("absent", ()))
        target = f"{views}; {sample['name']}"
    else:
        ((slot, box),) = boxes.items()
        target = f"{loc_box(box, sizes[slot], Mix.input_px)} {sample['name']}"
    return shown, rena_policy.OVERLAY_PROMPT, target


class VLDataset(torch.utils.data.Dataset):
    """A set's samples; with overlay, that share of those that name and box their object asked as overlays instead (a
    fresh draw each time, as AutolabelPrompt's)."""

    def __init__(self, root: pathlib.Path, overlay: float = 0.0):
        self._root = root
        self._overlay = overlay
        self.samples = [json.loads(line) for line in (root / "samples.jsonl").read_text().splitlines() if line]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        paths = sample.get("images") or {next(iter(rena_policy.CAMERAS)): sample["image"]}
        images = {
            slot: np.asarray(open_image(os.path.normpath(self._root / path)).convert("RGB"))
            for slot, path in paths.items()
        }
        rng = np.random.default_rng()
        if self._overlay and rng.random() < self._overlay and (turned := overlay(sample, images, rng)) is not None:
            images, prompt, target = turned
            return {"image": images, "prompt": prompt, "annotation": target}
        target = rena_policy.arms_in_order(sample["target"])
        if "views" in sample:
            sizes = {slot: (image.shape[1], image.shape[0]) for slot, image in images.items()}
            target = rena_policy.views(sample["boxes"], sizes, sample["views"].items(), absent=sample.get("absent", ()))
        return {"image": images, "prompt": sample["prompt"], "annotation": target}


@dataclasses.dataclass(frozen=True)
class VLInputs(transforms.DataTransformFn):
    """A vision-language sample as rena's model inputs: its images in their camera slots (one image: the base camera's),
    the other slots blank and masked out, zero state and actions that action_loss_mask keeps out of the flow and stage losses; the state is left
    out of the prompt, as it is of the robot frames state dropout drops."""

    action_horizon: int
    action_dim: int

    def __call__(self, data: dict) -> dict:
        images = data["image"]
        blank = np.zeros_like(next(iter(images.values())))
        slots = list(rena_policy.CAMERAS)
        return {
            "image": {slot: images.get(slot, blank) for slot in slots} | {"grounded_rgb": blank},
            "image_mask": {slot: np.bool_(slot in images) for slot in slots} | {"grounded_rgb": np.False_},
            "state": np.zeros(self.action_dim, np.float32),
            "actions": np.zeros((self.action_horizon, self.action_dim), np.float32),
            "task_stage": np.int32(0),
            "action_loss_mask": np.False_,
            "stage_loss_mask": np.False_,
            "drop_state": True,
            "prompt": data["prompt"],
            "annotation": data["annotation"],
        }


class MixedDataset(torch.utils.data.Dataset):
    """Every robot index, followed by as many vision-language samples as make them share of the whole, so an epoch
    trains each robot frame once. A vision-language index draws from one of the vision-language datasets (picked by
    weight, evenly by default), fixed per index and seed, as the loader's shuffling expects."""

    def __init__(
        self,
        robot: torch.utils.data.Dataset,
        vl: list[torch.utils.data.Dataset],
        share: float,
        seed: int,
        weights: list[float] | None = None,
    ):
        self._robot, self._vl, self._seed = robot, vl, seed
        self._len = round(len(robot) / (1 - share))
        w = np.ones(len(vl)) if not weights else np.asarray(weights, float)
        self._p = w / w.sum()

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int) -> dict:
        if index < len(self._robot):
            return self._robot[index]
        rng = np.random.default_rng((self._seed, index))
        source = self._vl[rng.choice(len(self._vl), p=self._p)]
        return source[int(rng.integers(len(source)))]
