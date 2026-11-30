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


class VLDataset(torch.utils.data.Dataset):
    def __init__(self, root: pathlib.Path):
        self._root = root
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
