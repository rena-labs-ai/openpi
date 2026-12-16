"""Score rena checkpoints on the grounding tasks' held-out frames (config.GROUNDING_HOLDOUTS, made by
scripts/prepare_dense_data.py tasks): each frame's greedily written answer, its boxes matched to the target's by camera
and its name to the target's. Writes OUT/<run>_<step>/<set>.json with each frame's answer and scores, <set>.png with a
few frames drawn (the target's boxes in green, the answer's in red), and prints each set's summary with its target
cross-entropy over the tokens training scores (the target loss mask).

Targets that write every camera (rena_policy.views) are scored per camera: on each camera the label boxes, the answer
boxes it (and its IoU), writes "none", or leaves it out; on each camera the label finds the object absent, the answer
writes "none", boxes it, or leaves it out; cameras the label leaves unknown are counted apart and never scored. A
single-image target is scored on the answer's first box, whether or not the answer names a camera before it.

    uv run scripts/eval_rena_grounding.py --config-name pi05_rena_tor_cotrain_grounding --out grounding \\
        --checkpoints CKPT_DIR/29000

On vl/rena_swap_*, whose frames ask to pick an object other than the one the robot is picking, each answered box is
also matched to the picked object's box (from meta/autolabel.jsonl), to tell finding the named object from boxing the
one the arm is going for.
"""

import dataclasses
import json
import pathlib
import re

from autolabel_prompts import CAMS
from autolabel_prompts import Mix
import jax
import numpy as np
from PIL import Image
from PIL import ImageDraw
import tyro

import openpi.models.model as _model
from openpi.policies import rena_policy
import openpi.shared.nnx_utils as nnx_utils
from openpi.training import vl_data
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms

SETS = (*_config.GROUNDING_HOLDOUTS, "vl/rena_inventory_toronto", "vl/rena_inventory_holdout")
LABELS = "rena/rena_autolabel_v4/meta/autolabel.jsonl"
# A box without a camera's name, as single-image targets write it.
IMAGE = "image"
LOCS = re.compile(r"(?:<loc\d{4}>){4}")
# A camera's entry: its box, "none", or a no-loss "none" that the label leaves unknown.
ENTRY = re.compile(r"(Right|Left|Wrist):\s*(⟦\s*none⟧|none|(?:<loc\d{4}>){4})")
# The sample's image key each camera name stands for: CAMS names the robot's cameras, rena_policy.CAMERAS the slots.
SLOT = {name: slot for name, cam in CAMS for slot, c in rena_policy.CAMERAS.items() if c == cam}


def bins(locs: str) -> np.ndarray:
    return np.array([int(v) for v in re.findall(r"\d{4}", locs)])


def parse(text: str) -> tuple[dict[str, np.ndarray], set[str], set[str], str]:
    """A text's boxes by camera (y0 x0 y1 x1 in <loc> bins; a box without a camera's name under IMAGE), the cameras it
    writes "none" for, those it leaves unknown, and the name after them ("" when there is none)."""
    boxes, nones, unknown = {}, set(), set()
    for cam, value in ENTRY.findall(text):
        if value.startswith("⟦"):
            unknown.add(cam)
        elif value == "none":
            nones.add(cam)
        else:
            boxes.setdefault(cam, bins(value))
    rest = ENTRY.sub("", text)
    if (bare := LOCS.search(rest)) is not None:
        boxes.setdefault(IMAGE, bins(bare.group()))
    name = re.sub(r"(?:<loc\d{4}>)+", "", rest).strip(" ;")
    return boxes, nones, unknown, name.lower()


def call(cam: str, boxes: dict, nones: set) -> str:
    return "box" if cam in boxes else "none" if cam in nones else "omitted"


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Boxes written with a corner before the other (y1 < y0) cover nothing."""
    inter = np.prod(np.clip(np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]), 0, None))
    union = np.prod(np.clip(a[2:] - a[:2], 0, None)) + np.prod(np.clip(b[2:] - b[:2], 0, None)) - inter
    return float(inter / union) if union > 0 else 0.0


def word_f1(got: str, want: str) -> float:
    g, w = got.split(), want.split()
    common = sum(min(g.count(t), w.count(t)) for t in set(w))
    return 2 * common / (len(g) + len(w)) if common else 0.0


def score(got_text: str, want_text: str) -> dict:
    got, got_nones, _, got_name = parse(got_text)
    want, want_nones, want_unknown, want_name = parse(want_text)
    result = {"answer": got_text, "target": want_text}
    if IMAGE in want:
        first = got.get(IMAGE)
        if first is None and (written := LOCS.search(got_text)) is not None:
            first = bins(written.group())
        value = iou(first, want[IMAGE]) if first is not None else 0.0
        result |= {"mean_iou": value, "all_hit": value >= 0.5, "camera_named": IMAGE not in got and bool(got)}
    elif want or want_nones:
        result |= {
            "box_calls": {cam: call(cam, got, got_nones) for cam in want},
            "none_calls": {cam: call(cam, got, got_nones) for cam in want_nones},
            "unknown_calls": {cam: call(cam, got, got_nones) for cam in want_unknown},
        }
    if want and IMAGE not in want:
        ious = {cam: iou(got[cam], box) if cam in got else 0.0 for cam, box in want.items()}
        result |= {
            "iou": ious,
            "mean_iou": float(np.mean(list(ious.values()))),
            "all_hit": all(v >= 0.5 for v in ious.values()),
            "cameras_exact": set(got) == set(want),
            "camera_recall": len(set(got) & set(want)) / len(want),
            "camera_precision": len(set(got) & set(want)) / len(got) if got else 0.0,
        }
    if want_name:
        result |= {"name_exact": got_name == want_name, "name_f1": word_f1(got_name, want_name)}
    return result


def picked_boxes(records: dict[int, dict], episode: int, frame: int) -> dict[str, np.ndarray]:
    """The box of the object the robot is picking at the frame, by camera, as the targets write boxes."""
    rec = records[episode]
    pick = next(sk for sk in rec["skills"] if sk["name"] == "pick")
    return parse(rena_policy.views(rena_policy.skill_boxes(pick, frame), rec["image_sizes"]))[0]


def swap_score(result: dict, picked: dict[str, np.ndarray]) -> dict:
    """Each answered box on a camera that sees both objects: on the named object, on the picked one, or on neither."""
    got = parse(result["answer"])[0]
    want = parse(result["target"])[0]
    calls = []
    for cam in got.keys() & want.keys() & picked.keys():
        named, wrong = iou(got[cam], want[cam]), iou(got[cam], picked[cam])
        calls.append("named" if named >= 0.5 else "picked" if wrong >= 0.5 else "neither")
    return {"swap_calls": calls}


def summarize(results: list[dict]) -> dict:
    out = {"n": len(results)}
    for key in (
        "mean_iou",
        "all_hit",
        "camera_named",
        "cameras_exact",
        "camera_recall",
        "camera_precision",
        "name_exact",
        "name_f1",
    ):
        if vals := [r[key] for r in results if key in r]:
            out[key] = round(float(np.mean(vals)), 3)
    for key in ("box_calls", "none_calls", "unknown_calls"):
        if calls := [c for r in results for c in r.get(key, {}).values()]:
            out[key] = {"n": len(calls)} | {
                k: round(calls.count(k) / len(calls), 3) for k in ("box", "none", "omitted")
            }
    per_cam = {}
    for r in results:
        for cam, v in r.get("iou", {}).items():
            per_cam.setdefault(cam, []).append(v)
    if per_cam:
        out["iou_by_camera"] = {c: round(float(np.mean(v)), 3) for c, v in sorted(per_cam.items())}
        out["hit_by_camera"] = {c: round(float(np.mean(np.array(v) >= 0.5)), 3) for c, v in sorted(per_cam.items())}
    if calls := [c for r in results for c in r.get("swap_calls", [])]:
        out["swap_boxes"] = {k: round(calls.count(k) / len(calls), 3) for k in ("named", "picked", "neither")}
    return out


def pixel_box(bins: np.ndarray, size: tuple[int, int]) -> list[float]:
    """y0 x0 y1 x1 <loc> bins over the padded square input -> x0 y0 x1 y1 pixels of an image of size (w, h)."""
    w, h = size
    scale = Mix.input_px / max(w, h)
    pad_x, pad_y = (Mix.input_px - w * scale) / 2, (Mix.input_px - h * scale) / 2
    v = bins / 1024 * Mix.input_px
    return [(v[1] - pad_x) / scale, (v[0] - pad_y) / scale, (v[3] - pad_x) / scale, (v[2] - pad_y) / scale]


def tile(root: pathlib.Path, sample: dict, result: dict, side: int = 240) -> Image.Image:
    """The sample's images in a row, the target's boxes in green and the answer's in red, captioned."""
    images = sample.get("images") or {IMAGE: sample["image"]}
    got = parse(result["answer"])[0]
    want = parse(result["target"])[0]
    if IMAGE in want and IMAGE not in got and got:
        got = {IMAGE: next(iter(got.values()))}
    panels = []
    for name in [n for n, _ in CAMS] if "images" in sample else [IMAGE]:
        image = Image.open(root / images[SLOT.get(name, IMAGE)]).convert("RGB")
        d = ImageDraw.Draw(image)
        width = max(2, round(max(image.size) / 150))
        for boxes, color in ((want, (0, 220, 0)), (got, (255, 0, 0))):
            if name in boxes:
                x0, y0, x1, y1 = pixel_box(boxes[name], image.size)
                d.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], outline=color, width=width)
        panels.append(image.resize((side, round(side * image.height / image.width))))
    row = Image.new("RGB", (side * len(panels), max(p.height for p in panels) + 28), "white")
    for i, p in enumerate(panels):
        row.paste(p, (i * side, 28))
    d = ImageDraw.Draw(row)
    d.text((2, 1), f"{sample['prompt']}  ->  {result['answer']}"[:150], fill=(0, 0, 0))
    d.text((2, 14), f"want: {result['target']}"[:150], fill=(0, 120, 0))
    return row


def stack(rows: list[Image.Image]) -> Image.Image:
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height
    return sheet


def main(
    config_name: str,
    checkpoints: list[str],
    out: pathlib.Path,
    sets: tuple[str, ...] = SETS,
    batch_size: int = 8,
    drawn: int = 12,
    # Frames per set, evenly spread over it: greedy decoding takes a few seconds a frame on a laptop GPU.
    limit: int = 300,
) -> None:
    from lerobot.common.constants import HF_LEROBOT_HOME

    from scripts.eval_rena_points import load_model

    config = _config.get_config(config_name)
    records = {r["episode_index"]: r for r in map(json.loads, (HF_LEROBOT_HOME / LABELS).read_text().splitlines())}
    for checkpoint in checkpoints:
        path = pathlib.Path(checkpoint)
        data_config = config.data.create(config.assets_dirs, config.model)
        data_config = dataclasses.replace(
            data_config, norm_stats=_checkpoints.load_norm_stats(path / "assets", data_config.asset_id)
        )
        sp = next(  # noqa: SLF001
            t for t in data_config.model_transforms.inputs if isinstance(t, _transforms.TokenizePrompt)
        ).tokenizer._tokenizer
        newline = sp.piece_to_id("\n")
        model = load_model(config, checkpoint)
        decode = nnx_utils.module_jit(model.decode_text, static_argnames=("max_tokens",))
        losses = nnx_utils.module_jit(model.compute_target_loss)
        name = f"{path.parent.name}_{path.name}"
        (out / name).mkdir(parents=True, exist_ok=True)
        for vl_set in sets:
            root = HF_LEROBOT_HOME / vl_set
            dataset = _data_loader.vl_dataset(vl_set, data_config, config.model.action_horizon)
            kept = np.unique(np.linspace(0, len(dataset) - 1, min(limit, len(dataset))).round().astype(int))
            samples = [vl_data.VLDataset(root).samples[i] for i in kept]
            inputs = [dataset[i] for i in kept]
            max_tokens = int(max(len(sp.encode(s["target"])) for s in samples)) + 6
            inputs += [inputs[-1]] * (-len(inputs) % batch_size)  # whole batches; the copies are dropped below
            ids, nll, weight = [], [], []
            for s in range(0, len(inputs), batch_size):
                batch = jax.tree.map(lambda *x: np.stack(x), *inputs[s : s + batch_size])
                observation = _model.Observation.from_dict(batch)
                ids.append(np.asarray(decode(observation, max_tokens=max_tokens)))
                nll.append(np.asarray(losses(jax.random.key(0), observation, batch["actions"])[1]))
                weight.append(np.asarray(batch["target_loss_mask"]))
            ids = np.concatenate(ids)[: len(samples)]
            nll, weight = np.concatenate(nll)[: len(samples)], np.concatenate(weight)[: len(samples)]
            target_ce = float((nll * weight).sum() / max(weight.sum(), 1))
            results = []
            for sample, written in zip(samples, ids, strict=True):
                row = written.tolist()
                answer = sp.decode(row[: row.index(newline)] if newline in row else row)
                result = score(answer, sample["target"]) | {"prompt": sample["prompt"]}
                if "swap" in vl_set:
                    result |= swap_score(result, picked_boxes(records, sample["episode_index"], sample["frame"]))
                results.append(result)
            summary = {"checkpoint": checkpoint, "set": vl_set, "target_ce": round(target_ce, 4)} | summarize(results)
            short = vl_set.split("/")[-1]
            (out / name / f"{short}.json").write_text(json.dumps({"summary": summary, "samples": results}, indent=1))
            picks = np.unique(np.linspace(0, len(samples) - 1, min(drawn, len(samples))).round().astype(int))
            stack([tile(root, samples[i], results[i]) for i in picks]).save(out / name / f"{short}.png")
            print(json.dumps(summary), flush=True)
        del model, decode, losses  # the jitted functions hold the weights too
        jax.clear_caches()


if __name__ == "__main__":
    tyro.cli(main)
