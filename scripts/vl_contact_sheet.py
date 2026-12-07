"""Contact sheets of vision-language sets (training.vl_data) as training sees them: each sample's images in slot order
with what the inputs show (a magenta outline is drawn into the input) and the boxes its target gives in green, then its
prompt and target. With --overlay, that share of the samples that name and box their object are asked as overlays.

    uv run scripts/vl_contact_sheet.py --sets vl/dense_rena vl/dense_molmo_mv --out SHEETS_DIR --overlay 0.5
"""

import pathlib
import re
import textwrap

from lerobot.common.constants import HF_LEROBOT_HOME
import numpy as np
from PIL import Image
from PIL import ImageDraw
import tyro

from openpi.policies import rena_policy
from openpi.training import vl_data

# The camera names targets give, by slot: rena's (autolabel_prompts.CAMS) and the Pantheon sets'.
SLOT_OF = {
    "Right": "base_0_rgb",
    "Left": "right_wrist_0_rgb",
    "Wrist": "left_wrist_0_rgb",
    "Scene": "base_0_rgb",
    "Left wrist": "left_wrist_0_rgb",
    "Right wrist": "right_wrist_0_rgb",
}
BOX = re.compile(r"(?:([A-Z][a-z]+(?: wrist)?): )?((?:<loc\d{4}>){4})")


def panel(sample: dict, height: int = 180, width: int = 740) -> Image.Image:
    """The sample's images side by side, its target's boxes in green, and its prompt and target below."""
    boxes = {SLOT_OF.get(label, "base_0_rgb"): locs for label, locs in BOX.findall(sample["annotation"])}
    shown = []
    for slot in rena_policy.CAMERAS:
        if slot not in sample["image"]:
            continue
        image = Image.fromarray(sample["image"][slot])
        if slot in boxes:
            x0, y0, x1, y1 = vl_data.box_fractions(boxes[slot], image.size)
            w, h = image.size
            ImageDraw.Draw(image).rectangle([x0 * w, y0 * h, x1 * w, y1 * h], outline=(0, 255, 0), width=2)
        shown.append(image)
    fit = min(height, (width - 4 * len(shown)) / sum(im.width / im.height for im in shown))
    shown = [im.resize((round(im.width * fit / im.height), round(fit))) for im in shown]
    canvas = Image.new("RGB", (width, height + 70), "white")
    x = 0
    for image in shown:
        canvas.paste(image, (x, 0))
        x += image.width + 4
    target = re.sub(r"(<loc\d{4}>){4}", "[box]", sample["annotation"])
    text = f"P: {sample['prompt']}\nT: {target}"
    lines = [w for line in text.splitlines() for w in textwrap.wrap(line, 95)][:5]
    ImageDraw.Draw(canvas).multiline_text((4, height + 2), "\n".join(lines), fill="black", spacing=1)
    return canvas


def sheet(name: str, out: pathlib.Path, n: int, overlay: float, columns: int = 3) -> None:
    dataset = vl_data.VLDataset(HF_LEROBOT_HOME / name, overlay)
    picks = np.linspace(0, len(dataset) - 1, min(n, len(dataset))).round().astype(int)
    panels = [panel(dataset[int(i)]) for i in picks]
    w, h = panels[0].size
    rows = -(-len(panels) // columns)
    canvas = Image.new("RGB", (columns * (w + 6), rows * (h + 6)), (200, 200, 200))
    for k, p in enumerate(panels):
        canvas.paste(p, ((k % columns) * (w + 6), (k // columns) * (h + 6)))
    path = out / f"{name.replace('/', '_')}.jpg"
    canvas.save(path, quality=85)
    print(f"{len(dataset)} samples, {len(panels)} drawn -> {path}")


def main(sets: list[str], out: pathlib.Path, n: int = 24, overlay: float = 0.0) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in sets:
        sheet(name, out, n, overlay)


if __name__ == "__main__":
    tyro.cli(main)
