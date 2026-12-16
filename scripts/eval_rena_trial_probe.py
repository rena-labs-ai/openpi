"""Where a rena checkpoint thinks an eval trial's target is, on the raw frames the policy acted on, against a label box
per camera: the annotation it writes for the trial's own prompt without the state (the robot frames' language target,
Pi0.decode_text) and, as a control, its answer to "detect <target>" on each camera alone (Pi0.decode_locs). Where the
annotation's subtask names an object, that object is detected too, on each camera the annotation boxed, to tell whether
the annotation's boxes follow the prompt's target or its own subtask's. With --names (a JSON {block: {"name": ...}}),
each block's prompt and detect query name its target by that name instead.

    uv run scripts/eval_rena_trial_probe.py --config-name pi05_rena_cotrain_grounding_mv_picktail_v6 --checkpoint CKPT --trials DIR --out OUT

DIR holds trials.jsonl (one trial per line: its record, prompt target, outcome, policy and label {camera: [x0, y0, x1,
y1] fractions}) and the records/ it names: the eval server's recorded requests, whose inputs/* are the request as sent.
Writes OUT/<checkpoint>.json with every trial's boxes and IoUs, each trial drawn in OUT/<checkpoint>/ (the label in
green, the annotation's boxes in red, detect's in blue, the subtask object's in yellow), and
OUT/<checkpoint>_<outcome>.png sheets of its own trials.
"""

import json
import pathlib
import re

from autolabel_prompts import CAMS
from autolabel_prompts import Mix
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from PIL import ImageDraw
import tyro

import openpi.models.model as _model
import openpi.shared.nnx_utils as nnx_utils
from openpi.training import vl_data
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.transforms as _transforms

NAMES = dict(CAMS)  # "Right" -> "image_0"
VIEW = re.compile(r"(Right|Left|Wrist): ((?:<loc\d{4}>){4})")
SUBTASK = re.compile(r"; pick up the ([^;]+)")


def fractions(bins: list[int], size: tuple[int, int]) -> list[float]:
    """(y0, x0, y1, x1) <loc> bins over the padded square input -> (x0, y0, x1, y1) fractions of a (w, h) image."""
    w, h = size
    scale = Mix.input_px / max(w, h)
    pad_x, pad_y = (Mix.input_px - w * scale) / 2, (Mix.input_px - h * scale) / 2
    y0, x0, y1, x1 = ((b + 0.5) / 1024 * Mix.input_px for b in bins)
    return [
        (x0 - pad_x) / (w * scale),
        (y0 - pad_y) / (h * scale),
        (x1 - pad_x) / (w * scale),
        (y1 - pad_y) / (h * scale),
    ]


def iou(a: list[float] | None, b: list[float] | None) -> float:
    if a is None or b is None or a[2] <= a[0] or a[3] <= a[1]:  # an inverted box is a miss
        return 0.0
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def request(path: pathlib.Path) -> dict:
    """The recorded request as sent, without the boxes the eval server drew from Gemini's answer."""
    z = np.load(path, allow_pickle=True)
    req = {k.removeprefix("inputs/"): z[k] for k in z.files if k.startswith("inputs/") and "target_boxes" not in k}
    req["prompt"] = str(req["prompt"])
    return req


def batches(samples: list[dict], size: int):
    padded = samples + [samples[-1]] * (-len(samples) % size)
    for s in range(0, len(padded), size):
        yield s, jax.tree.map(lambda *x: np.stack(x), *padded[s : s + size])


def sheet(trial: dict, frames: dict, boxes: dict[str, dict]) -> Image.Image:
    """The trial's three cameras side by side, each with its label and the checkpoint's boxes."""
    tiles = []
    for _, cam in CAMS:
        image = Image.fromarray(frames[cam]).convert("RGB")
        d = ImageDraw.Draw(image)
        w, h = image.size
        for box, colour in ((trial["label"].get(cam), (0, 255, 0)), *((b.get(cam), c) for b, c in boxes.values())):
            if box:
                xs, ys = sorted((box[0] * w, box[2] * w)), sorted((box[1] * h, box[3] * h))
                d.rectangle([xs[0], ys[0], xs[1], ys[1]], outline=colour, width=4)
        tiles.append(image.resize((round(240 * w / h), 240)))
    out = Image.new("RGB", (sum(t.width for t in tiles), 256), "black")
    x = 0
    for t in tiles:
        out.paste(t, (x, 16))
        x += t.width
    ImageDraw.Draw(out).text(
        (2, 2), f"{trial['block']} #{trial['trial']} {trial['outcome']}: {trial['prompt']}", fill=(255, 255, 255)
    )
    return out


def main(
    config_name: str,
    checkpoint: pathlib.Path,
    trials: pathlib.Path,
    out: pathlib.Path,
    batch_size: int = 8,
    max_tokens: int = 48,
    names: pathlib.Path | None = None,
) -> None:
    config = _config.get_config(config_name)
    data_config = config.data.create(config.assets_dirs, config.model)
    norm_stats = _checkpoints.load_norm_stats(checkpoint / "assets", data_config.asset_id)
    normalize = _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm)
    robot_inputs = _transforms.compose(
        [*data_config.data_transforms.inputs, normalize, *data_config.model_transforms.inputs]
    )
    vl_inputs = _transforms.compose(
        [
            vl_data.VLInputs(config.model.action_horizon, norm_stats["state"].mean.shape[-1]),
            normalize,
            *data_config.model_transforms.inputs,
        ]
    )
    tokenizer = next(t for t in data_config.model_transforms.inputs if isinstance(t, _transforms.TokenizePrompt))
    sp = tokenizer.tokenizer._tokenizer  # noqa: SLF001

    rows = [json.loads(line) for line in (trials / "trials.jsonl").read_text().splitlines()]
    rows = [r for r in rows if r["record"] and r["label"]]
    named = json.loads(names.read_text()) if names else {}
    frames, sizes = [], []
    for r in rows:
        req = request(trials / "records" / r["record"])
        r["prompt"] = req["prompt"]
        if r["block"] in named:  # the block's target by a specific name instead of the eval's generic one
            r["target"] = named[r["block"]]["name"]
            r["prompt"] = f"pick {r['target']}"
        frames.append({cam: req[f"observation.images.{cam}"] for _, cam in CAMS})
        sizes.append({cam: (im.shape[1], im.shape[0]) for cam, im in frames[-1].items()})

    params = _model.restore_params(checkpoint / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    model = config.model.load(params)
    decode_text = nnx_utils.module_jit(model.decode_text, static_argnames=("max_tokens",))
    decode_locs = nnx_utils.module_jit(model.decode_locs)

    # the annotation, as the robot frames' targets were learnt: the prompt without the state
    samples = [
        robot_inputs({**request(trials / "records" / r["record"]), "prompt": r["prompt"], "drop_state": True})
        for r in rows
    ]
    for s, batch in batches(samples, batch_size):
        tokens = np.asarray(decode_text(_model.Observation.from_dict(batch), max_tokens=max_tokens))
        for i, r in enumerate(rows[s : s + batch_size]):
            r["annotation"] = sp.decode([int(t) for t in tokens[i]]).split("\n")[0]
            r["annotation_boxes"] = {
                NAMES[name]: fractions([int(b) for b in re.findall(r"\d{4}", locs)], sizes[s + i][NAMES[name]])
                for name, locs in VIEW.findall(r["annotation"])
            }

    # detect, as the vision-language data asks it: the prompt's target on each labelled camera, and the object the
    # annotation's subtask names on each camera the annotation boxed
    for r in rows:
        m = SUBTASK.search(r["annotation"])
        r["subtask_object"] = m.group(1).strip() if m else None
        r["detect_boxes"], r["subtask_detect_boxes"] = {}, {}
    queries = [(k, cam, "detect_boxes", r["target"]) for k, r in enumerate(rows) for cam in r["label"]]
    queries += [
        (k, cam, "subtask_detect_boxes", r["subtask_object"])
        for k, r in enumerate(rows)
        if r["subtask_object"]
        for cam in r["annotation_boxes"]
    ]
    samples = [
        vl_inputs({"image": frames[k][cam], "prompt": f"detect {what}", "annotation": ""})
        for k, cam, _, what in queries
    ]
    for s, batch in batches(samples, batch_size):
        bins = np.asarray(decode_locs(_model.Observation.from_dict(batch)))
        for i, (k, cam, key, _) in enumerate(queries[s : s + batch_size]):
            rows[k][key][cam] = fractions([int(b) for b in bins[i]], sizes[k][cam])

    for r in rows:
        r["iou"] = {
            kind: {cam: iou(r[f"{kind}_boxes"].get(cam), box) for cam, box in r["label"].items()}
            for kind in ("annotation", "detect")
        }
        # where the annotation's boxes sit: on the model's own detection of the subtask's object, or not
        r["iou"]["annotation_vs_subtask_detect"] = {
            cam: iou(box, r["subtask_detect_boxes"].get(cam)) for cam, box in r["annotation_boxes"].items()
        }
    out.mkdir(parents=True, exist_ok=True)
    name = f"{checkpoint.parent.name}_{checkpoint.name}"
    (out / f"{name}.json").write_text(json.dumps(rows, indent=1))
    policy = checkpoint.parent.name
    tiles = [
        sheet(
            r,
            frames[k],
            {
                "annotation": (r["annotation_boxes"], (255, 0, 0)),
                "detect": (r["detect_boxes"], (0, 128, 255)),
                "subtask": (r["subtask_detect_boxes"], (255, 220, 0)),
            },
        )
        for k, r in enumerate(rows)
    ]
    (out / name).mkdir(exist_ok=True)
    for r, tile in zip(rows, tiles, strict=True):
        r["image"] = f"{name}/{r['block'].replace('/', '_')}_{r['trial']}_{r['policy'].split('/')[0]}.jpg"
        tile.save(out / r["image"], quality=85)
    (out / f"{name}.json").write_text(json.dumps(rows, indent=1))
    own = [k for k, r in enumerate(rows) if r["policy"].split("/")[0] == policy]
    for outcome in sorted({rows[k]["outcome"] for k in own}):
        picked = [tiles[k] for k in own if rows[k]["outcome"] == outcome]
        page = Image.new("RGB", (max(t.width for t in picked), 256 * len(picked)), "white")
        for j, t in enumerate(picked):
            page.paste(t, (0, 256 * j))
        page.save(out / f"{name}_{outcome.replace(' ', '_')}.png")
    print(f"{len(rows)} trials scored, {len(own)} of them {policy}'s -> {out}")
    del model, decode_text, decode_locs


if __name__ == "__main__":
    tyro.cli(main)
