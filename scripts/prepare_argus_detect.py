"""A "detect <name>" vision-language dataset (training.vl_data) from inventory boxes on the Argus sets' frames, in the
format of rena_inventory: one sample per boxed name, the box as PaliGemma <loc> tokens over the padded square input.
The boxes come from rena-al's labelling runs, one JSONL line per frame ({dataset, split, image, boxes: {name: {box}}}),
each an agreement of two open-vocabulary detectors; given several runs, a frame's name keeps the first run's box.
Images stay where the Argus sets hold them (vl/argus_<dataset>/images), referred to relatively, so the set copies with
them. Held-out episodes' frames go to OUT/val.

    uv run scripts/prepare_argus_detect.py --boxes AGREED.jsonl [MORE.jsonl ...] --out $HF_LEROBOT_HOME/vl/argus_inventory
"""

import json
import os
import pathlib

from autolabel_prompts import Mix
from autolabel_prompts import loc_box
from PIL import Image
import tyro


def main(boxes: list[pathlib.Path], out: pathlib.Path) -> None:
    frames = {}
    for path in boxes:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            f = frames.setdefault(r["image"], {"split": r["split"], "dataset": r["dataset"], "boxes": {}})
            for name, b in r["boxes"].items():
                f["boxes"].setdefault(name, b["box"])
    splits = {"train": [], "val": []}
    for image, f in sorted(frames.items()):
        root = out if f["split"] == "train" else out / "val"
        rel = os.path.relpath(image, root)
        size = Image.open(image).size
        for name, raw in f["boxes"].items():
            box = [max(0.0, min(1.0, v)) for v in raw]
            splits[f["split"]].append(
                {
                    "image": rel,
                    "prompt": f"detect {name}",
                    "target": loc_box(box, size, Mix.input_px),
                    "dataset": f["dataset"],
                }
            )
    for split, samples in splits.items():
        root = out if split == "train" else out / "val"
        root.mkdir(parents=True, exist_ok=True)
        (root / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
        print(f"{split}: {len(samples)} boxes on {len({s['image'] for s in samples})} frames -> {root}")


if __name__ == "__main__":
    tyro.cli(main)
