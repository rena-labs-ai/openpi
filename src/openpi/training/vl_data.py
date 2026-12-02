"""Vision-language data for co-training rena's pi0.5: images with a prompt and the answer the backbone learns as its
target, mixed into the robot frames. A dataset is a folder under HF_LEROBOT_HOME holding samples.jsonl, one
{"image": path relative to the folder, "prompt": ..., "target": ...} per line, and the images; a sample shot by
several cameras names one per camera slot instead, as "images": {slot: path} (rena_policy.CAMERAS' slots). A set's
images may be packed into <set>/images.zip (scripts/pack_vl_images.py, for clusters that cap how many files one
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

ONE_BOX = re.compile(r"^(?:<loc(\d{4})>){4}$")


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


def identification(sample: dict, images: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], str, str] | None:
    """A "detect <name>" sample of one image and one box turned around: the box drawn on the image, IDENTIFY_PROMPT,
    and the name as the target; None for any other sample."""
    if len(images) != 1 or not sample["prompt"].startswith("detect ") or not ONE_BOX.match(sample["target"]):
        return None
    ((slot, image),) = images.items()
    box = box_fractions(sample["target"], (image.shape[1], image.shape[0]))
    drawn = rena_policy.draw_box(image, box)
    return {slot: drawn}, rena_policy.IDENTIFY_PROMPT, sample["prompt"].removeprefix("detect ")


class VLDataset(torch.utils.data.Dataset):
    """A set's samples; with identify, that share of its one-box detect samples drawn as identifications instead (a
    fresh draw each time, as AutolabelPrompt's)."""

    def __init__(self, root: pathlib.Path, identify: float = 0.0):
        self._root = root
        self._identify = identify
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
        turned = identification(sample, images) if self._identify else None
        if turned is not None and np.random.default_rng().random() < self._identify:
            images, prompt, target = turned
            return {"image": images, "prompt": prompt, "annotation": target}
        return {"image": images, "prompt": sample["prompt"], "annotation": sample["target"]}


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
    """The robot dataset's indices, each one drawn instead, with probability share, from one of the vision-language
    datasets (picked by weight, evenly by default); fixed per index and seed, as the loader's shuffling expects."""

    def __init__(
        self,
        robot: torch.utils.data.Dataset,
        vl: list[torch.utils.data.Dataset],
        share: float,
        seed: int,
        weights: list[float] | None = None,
    ):
        self._robot, self._vl, self._share, self._seed = robot, vl, share, seed
        w = np.ones(len(vl)) if not weights else np.asarray(weights, float)
        self._p = w / w.sum()

    def __len__(self) -> int:
        return len(self._robot)

    def __getitem__(self, index: int) -> dict:
        rng = np.random.default_rng((self._seed, index))
        if rng.random() < self._share:
            source = self._vl[rng.choice(len(self._vl), p=self._p)]
            return source[int(rng.integers(len(source)))]
        return self._robot[index]
