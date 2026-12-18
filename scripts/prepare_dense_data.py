"""Vision-language "detect <name>" sets (training.vl_data) from rena-al's dense inventory boxes (argus_track/dense: names
from each episode's inventory boxed by two agreeing detectors at 0.5 fps on every camera, and the moments a name is
matched across cameras; rena_mv reads the same from the label store's inventory.json files), and held-out sets of
the robot frames' grounding tasks. Frames are decoded from the videos argus_track/dense_items.jsonl names, at the
frame the detectors saw, and saved with their longest side at most --max-side pixels. Every sample gives its "name"
and "boxes", so training can ask it as an overlay (vl_data.overlay).

    # our episodes' boxes, one image each, on rena_split's train part only
    uv run scripts/prepare_dense_data.py rena --dense DENSE --items ITEMS --videos AUTOLABEL_DATA \
        --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v4 --out $HF_LEROBOT_HOME/vl/dense_rena
    # our episodes' boxes from the label store's inventory.json files, every camera a sample's image in its slot, as
    # the robot frames' grounding tasks show them
    uv run scripts/prepare_dense_data.py rena_mv --labels LABELS --items ITEMS --videos AUTOLABEL_DATA \
        --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v6 --out $HF_LEROBOT_HOME/vl/dense_rena_mv
    # a Pantheon set's boxes, one image each (the one-camera human sets)
    uv run scripts/prepare_dense_data.py single --set openaoe --dense DENSE --items ITEMS --videos ~/vl-data \
        --out $HF_LEROBOT_HOME/vl/dense_openaoe
    # a Pantheon set's multi-view moments, every camera a sample's image in its slot
    uv run scripts/prepare_dense_data.py multiview --set molmo --dense DENSE --items ITEMS --videos ~/vl-data \
        --out $HF_LEROBOT_HOME/vl/dense_molmo_mv
    # the grounding tasks on our held-out and Toronto episodes, as training prompts them
    uv run scripts/prepare_dense_data.py tasks --items ITEMS --videos AUTOLABEL_DATA \
        --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v4 --out $HF_LEROBOT_HOME/vl

A Pantheon set holds out one episode in twenty whole into OUT/val, by crc32 of its file as prepare_argus_data.py does,
so the dense and the subtask sets hold out the same episodes.
"""

import collections
from collections.abc import Container, Iterable
from concurrent.futures import ProcessPoolExecutor
import json
import pathlib
import re
import zlib

from autolabel_prompts import CAMS
from autolabel_prompts import Mix
from autolabel_prompts import loc_box
import av
import numpy as np
from PIL import Image
from prepare_argus_data import camera_slots
from prepare_argus_data import up_one
from prepare_rena_inventory import CAMERA_SWAP_ROBOTS
from prepare_rena_inventory import by_recording
from prepare_rena_inventory import inventories
from prepare_rena_inventory import moments as boxed_moments
from prepare_rena_inventory import recording
from prepare_rena_inventory import robot
import tqdm
import tyro

from openpi.policies import rena_policy

# The Pantheon cameras by slot, as a multi-view target names them.
VIEWS = {"Scene": "base_0_rgb", "Right wrist": "right_wrist_0_rgb", "Left wrist": "left_wrist_0_rgb"}
# The rena cameras' names in a multi-view target by camera (autolabel_prompts.CAMS), and their slots.
RENA_SLOTS = {cam: slot for slot, cam in rena_policy.CAMERAS.items()}
RENA_VIEWS = {name: RENA_SLOTS[cam] for name, cam in CAMS}
# The grounding tasks' held-out sets: rena_<name>_toronto and rena_<name>_holdout.
TASK_SETS = {"swap": "swap", "overlay": "overlay", "detect": "mvdetect"}


def askable(name: str) -> bool:
    """A name that stands for one object: not one of several numbered copies ("water bottle 2") or told apart from like
    objects by a parenthetical ("purple can (right)")."""
    return "(" not in name and not re.search(r"\s\d+$", name)


def stem(key: str) -> str:
    return key.replace("/", "__")


def frames_at(video: pathlib.Path, times: list[float]) -> dict[float, Image.Image]:
    """The frame shown at each time (s), the first whose index / fps reaches it less half a frame, as rena-al's
    dense_detect.py sampled the frames it boxed."""
    want = sorted(set(times))
    out, k = {}, 0
    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        fps = float(stream.average_rate)
        for i, frame in enumerate(container.decode(stream)):
            while k < len(want) and i / fps >= want[k] - 0.5 / fps:
                out[want[k]] = frame.to_image()
                k += 1
            if k == len(want):
                break
    return out


def save(image: Image.Image, out: pathlib.Path, name: str, max_side: int) -> tuple[str, tuple[int, int]]:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    image.save(out / "images" / name, quality=90)
    return f"images/{name}", image.size


def save_frames(
    key: str, videos: dict, times: list[float], out: pathlib.Path, max_side: int
) -> dict[tuple[str, float], tuple[str, tuple[int, int]]]:
    """Every camera's frame at each time, saved: (camera, t) -> (path, size)."""
    return {
        (cam, t): save(im, out, f"{stem(key)}_{cam}_{t:.1f}.jpg", max_side)
        for cam in videos
        for t, im in frames_at(videos[cam], times).items()
    }


def single_job(args: tuple[str, dict, list[dict], pathlib.Path, int]) -> list[dict]:
    """One image per boxed (t, camera, name) of an episode: "detect <name>" and its box."""
    key, videos, boxes, out, max_side = args
    samples = []
    for cam in sorted({b["cam"] for b in boxes}):
        mine = [b for b in boxes if b["cam"] == cam]
        frames = frames_at(videos[cam], [b["t"] for b in mine])
        saved = {t: save(im, out, f"{stem(key)}_{cam}_{t:.1f}.jpg", max_side) for t, im in frames.items()}
        for b in mine:
            if b["t"] not in saved:
                continue
            path, size = saved[b["t"]]
            samples.append(
                {
                    "image": path,
                    "prompt": f"detect {b['name']}",
                    "target": loc_box(b["box"], size, Mix.input_px),
                    "name": b["name"],
                    "boxes": {"image": b["box"]},
                    "episode": key,
                    "t": b["t"],
                    "cam": cam,
                }
            )
    return samples


def multiview_job(args: tuple[str, dict, list[dict], pathlib.Path, int]) -> list[dict]:
    """One sample per moment of an episode: every camera in its slot but those whose box of the name the others do not
    agree with, "detect <name>", and its box on each agreeing camera in rena_policy.VIEW_ORDER, the other cameras
    shown left out of the loss (rena_policy.views)."""
    key, videos, rows, out, max_side = args
    slots = camera_slots(list(videos))
    saved = save_frames(key, {cam: videos[cam] for cam in slots}, sorted({r["t"] for r in rows}), out, max_side)
    samples = []
    for r in rows:
        shown = [c for c in slots if c not in r["suspect"] and (c, r["t"]) in saved]
        boxes = {slots[c]: r["boxes"][c] for c in r["agree"] if c in shown}
        if len(boxes) < 2:
            continue
        images = {slots[c]: saved[(c, r["t"])][0] for c in shown}
        sizes = {slots[c]: saved[(c, r["t"])][1] for c in shown}
        views = {name: slot for name, slot in VIEWS.items() if slot in images}
        samples.append(
            {
                "images": images,
                "prompt": f"detect {r['name']}",
                "target": rena_policy.views(boxes, sizes, views.items()),
                "name": r["name"],
                "boxes": boxes,
                "views": views,
                "episode": key,
                "t": r["t"],
            }
        )
    return samples


def rena_moments(key: str, inv: dict) -> tuple[list[dict], dict[str, int]]:
    """Each (t, name) the detectors boxed in the recording's inventory, as {"t", "name", "boxes": {camera: box},
    "absent": [camera]}: a name boxed on one camera keeps its box, one boxed on several only those the cameras agree on
    with no look-alike in the recording, the others left unknown, as a box that may be of another copy costs more than
    one left out; then the views' boxes and absent cameras (prepare_rena_inventory.moments). A moment the views flag,
    of a robot in CAMERA_SWAP_ROBOTS, or that keeps no box is left out. Also how many of the kept moments' boxed
    cameras were left unknown ("doubtful"), and how many moments were left out."""
    counts = dict.fromkeys(("doubtful", "dropped", "no box"), 0)
    moments = []
    for (t, name), m in sorted(boxed_moments(inv).items()):
        if not askable(name):
            continue
        if m["wrong"] or robot(key) in CAMERA_SWAP_ROBOTS:
            counts["dropped"] += 1
            continue
        found = m["found"]
        trusted = found if len(found) == 1 else {cam: found[cam] for cam in m["agree"]}
        kept = trusted | m["added"]
        if not kept:
            counts["no box"] += 1
            continue
        counts["doubtful"] += len(found.keys() - kept.keys() - set(m["absent"]))
        moments.append({"t": t, "name": name, "boxes": kept, "absent": sorted(m["absent"])})
    return moments, counts


def rena_mv_sample(key: str, moment: dict, saved: dict[tuple[str, float], tuple[str, tuple[int, int]]]) -> dict | None:
    """A moment as the robot frames' detect task asks it: every camera in its slot, "detect <name>", and each camera's
    view of it (rena_policy.views); None where a camera's frame is missing."""
    t = moment["t"]
    if any((cam, t) not in saved for cam in RENA_SLOTS):
        return None
    boxes = {RENA_SLOTS[cam]: box for cam, box in moment["boxes"].items()}
    absent = [RENA_SLOTS[cam] for cam in moment["absent"]]
    sizes = {slot: saved[(cam, t)][1] for cam, slot in RENA_SLOTS.items()}
    return {
        "images": {slot: saved[(cam, t)][0] for cam, slot in RENA_SLOTS.items()},
        "prompt": f"detect {moment['name']}",
        "target": rena_policy.views(boxes, sizes, RENA_VIEWS.items(), absent=absent),
        "name": moment["name"],
        "boxes": boxes,
        "absent": absent,
        "views": RENA_VIEWS,
        "episode": key,
        "t": t,
    }


def rena_mv_job(args: tuple[str, dict, list[dict], pathlib.Path, int]) -> list[dict]:
    """One sample per moment of an episode (rena_mv_sample)."""
    key, videos, moments, out, max_side = args
    saved = save_frames(key, {cam: videos[cam] for cam in RENA_SLOTS}, sorted({m["t"] for m in moments}), out, max_side)
    return [s for m in moments if (s := rena_mv_sample(key, m, saved)) is not None]


def task_job(args: tuple[int, dict, list[tuple[int, dict]], float, pathlib.Path, int]) -> list[dict]:
    """The episode's frames as the grounding task prompted them: every camera in its slot (rena_policy.CAMERAS), the
    boxes the task outlines drawn on, as RenaInputs draws them."""
    episode, videos, prompted, fps, out, max_side = args
    slot_of = {cam: slot for slot, cam in rena_policy.CAMERAS.items()}
    frames = {cam: frames_at(videos[cam], [f / fps for f, _ in prompted]) for cam in slot_of}
    samples = []
    for frame, data in prompted:
        if any(frame / fps not in frames[cam] for cam in slot_of):
            continue
        images = {}
        for cam, slot in slot_of.items():
            image = np.asarray(frames[cam][frame / fps].convert("RGB"))
            if cam in data["target_boxes"]:
                image = rena_policy.draw_box(image, data["target_boxes"][cam])
            images[slot] = save(Image.fromarray(image), out, f"{episode:05d}_{frame:05d}_{cam}.jpg", max_side)[0]
        samples.append(
            {"images": images, "prompt": data["prompt"], "target": data["annotation"], "episode_index": episode}
            | {"frame": frame}
        )
    return samples


def run(job, jobs: list, workers: int) -> list[list[dict]]:
    with ProcessPoolExecutor(workers) as ex:
        return list(tqdm.tqdm(ex.map(job, jobs), total=len(jobs)))


def write(out: pathlib.Path, samples: list[dict], val: list[dict] | None = None) -> None:
    (out / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
    if val is not None:
        (out / "val").mkdir(exist_ok=True)
        (out / "val" / "samples.jsonl").write_text("".join(json.dumps(up_one(s)) + "\n" for s in val))
    print(f"{len(samples)} samples" + ("" if val is None else f", {len(val)} held out") + f" -> {out}")


def items_of(items: pathlib.Path, kind: str, videos: pathlib.Path) -> dict[str, dict]:
    """Each episode's videos by camera, rena's under the autolabel data folder, the Pantheon sets' under vl-data."""
    out = {}
    for line in items.read_text().splitlines():
        it = json.loads(line)
        if it["kind"] == kind:
            out[it["key"]] = {c: videos / p.removeprefix("rena/") for c, p in it["videos"].items()}
    return out


def held_out(key: str) -> bool:
    """Whether prepare_argus_data.py holds the Pantheon episode out: crc32 of its file, one in twenty."""
    return zlib.crc32(f"{key.split('/', 1)[1]}.json".encode()) % 20 == 0


def joined(keys: Iterable[str], records: list[dict]) -> dict[str, dict]:
    """Each rena-al key's dataset record, the one of its recording; by_recording leaves some records out."""
    records = by_recording(records)
    return {key: rec for key in keys if (rec := records.get(recording(key)))}


def boxed(path: pathlib.Path) -> list[dict]:
    return [b for b in json.loads(path.read_text())["boxes"] if askable(b["name"])]


def rena(
    dense: pathlib.Path,
    items: pathlib.Path,
    videos: pathlib.Path,
    dataset: pathlib.Path,
    out: pathlib.Path,
    max_side: int = 448,
    workers: int = 22,
) -> None:
    """vl/dense_rena: every boxed (t, camera, name) of our episodes in rena_split's train part (no holdout, no
    Toronto), one image each."""
    from openpi.training import config

    labels = dataset / "meta/autolabel.jsonl"
    train = config.rena_split(labels, config.TORONTO)["train"]
    episodes = items_of(items, "rena", videos)
    records = joined(episodes, [json.loads(line) for line in labels.read_text().splitlines()])
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [
        (key, vids, boxed(dense / "boxes/rena" / f"{stem(key)}.json"), out, max_side)
        for key, vids in sorted(episodes.items())
        if key in records
        and records[key]["episode_index"] in train
        and (dense / "boxes/rena" / f"{stem(key)}.json").exists()
    ]
    write(out, [s for samples in run(single_job, jobs, workers) for s in samples])


def rena_mv_moments(
    labels: pathlib.Path, keys: Iterable[str], records: list[dict], train: Container[int]
) -> tuple[dict[str, list[dict]], collections.Counter]:
    """Each rena-al key's moments (rena_moments) from its record's inventory.json in the label store LABELS, for the
    keys whose record is in rena_split's train part; and rena_moments' counts over them."""
    records = joined(keys, records)
    invs = inventories(labels, records.values())
    counts = collections.Counter()
    out = {}
    for key, rec in sorted(records.items()):
        if rec["episode_index"] not in train or rec["source_key"] not in invs:
            continue
        moments, c = rena_moments(rec["source_key"], invs[rec["source_key"]])
        counts.update(c)
        if moments:
            out[key] = moments
    return out, counts


def rena_mv(
    labels: pathlib.Path,
    items: pathlib.Path,
    videos: pathlib.Path,
    dataset: pathlib.Path,
    out: pathlib.Path,
    max_side: int = 448,
    workers: int = 22,
) -> None:
    """vl/dense_rena_mv: every boxed (t, name) of our episodes in rena_split's train part (no holdout, no Toronto), from
    their recordings' inventory.json in the label store LABELS, every camera in its slot, answered as the robot frames'
    detect task answers (rena_mv_moments)."""
    from openpi.training import config

    records = dataset / "meta/autolabel.jsonl"
    train = config.rena_split(records, config.TORONTO)["train"]
    episodes = items_of(items, "rena", videos)
    moments, counts = rena_mv_moments(
        labels, episodes, [json.loads(line) for line in records.read_text().splitlines()], train
    )
    print(
        f"{counts['doubtful']} doubtful cameras left unknown; {counts['dropped']} moments dropped by the labels, "
        f"{counts['no box']} left with no box"
    )
    jobs = [(key, episodes[key], ms, out, max_side) for key, ms in moments.items()]
    (out / "images").mkdir(parents=True, exist_ok=True)
    write(out, [s for samples in run(rena_mv_job, jobs, workers) for s in samples])


def single(
    set: str,
    dense: pathlib.Path,
    items: pathlib.Path,
    videos: pathlib.Path,
    out: pathlib.Path,
    max_side: int = 448,
    workers: int = 22,
) -> None:
    """vl/dense_<set>: every boxed (t, camera, name) of a Pantheon set, one image each."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [
        (key, vids, boxed(dense / "boxes/argus" / f"{stem(key)}.json"), out, max_side)
        for key, vids in sorted(items_of(items, "argus", videos).items())
        if key.split("/")[0] == set and (dense / "boxes/argus" / f"{stem(key)}.json").exists()
    ]
    results = run(single_job, jobs, workers)
    write(
        out,
        [s for job, samples in zip(jobs, results, strict=True) if not held_out(job[0]) for s in samples],
        [s for job, samples in zip(jobs, results, strict=True) if held_out(job[0]) for s in samples],
    )


def multiview(
    set: str,
    dense: pathlib.Path,
    items: pathlib.Path,
    videos: pathlib.Path,
    out: pathlib.Path,
    max_side: int = 448,
    workers: int = 22,
) -> None:
    """vl/dense_<set>_mv: a Pantheon set's moments boxed on two or more agreeing cameras with no look-alike in the
    episode (argus_track/dense/multiview/final), every camera in its slot."""
    rows = [json.loads(line) for line in (dense / "multiview/final" / f"{set}.jsonl").read_text().splitlines()]
    by_key = {}
    for r in rows:
        if len(r["agree"]) >= 2 and not r["lookalike"] and askable(r["name"]):
            by_key.setdefault(r["key"], []).append(r)
    vids = items_of(items, "argus", videos)
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(key, vids[key], rs, out, max_side) for key, rs in sorted(by_key.items()) if key in vids]
    results = run(multiview_job, jobs, workers)
    write(
        out,
        [s for job, samples in zip(jobs, results, strict=True) if not held_out(job[0]) for s in samples],
        [s for job, samples in zip(jobs, results, strict=True) if held_out(job[0]) for s in samples],
    )


def tasks(
    items: pathlib.Path,
    videos: pathlib.Path,
    dataset: pathlib.Path,
    out: pathlib.Path,
    n: int = 300,
    every: int = 3,
    seed: int = 0,
    max_side: int = 448,
    workers: int = 22,
    inventory: str | None = None,
) -> None:
    """vl/rena_{swap,overlay,mvdetect}_{toronto,holdout}: at most n frames each of our held-out and Toronto episodes,
    evenly spread over those (every `every`th frame of each episode) a grounding task fits, prompted by
    rena_policy.AutolabelPrompt with that task alone and a fixed seed, so their text is training's."""
    from openpi.training import config

    inventory = inventory or config.GROUNDING_INVENTORY
    labels = dataset / "meta/autolabel.jsonl"
    records = [json.loads(line) for line in labels.read_text().splitlines()]
    split = config.rena_split(labels, config.TORONTO)
    episodes = items_of(items, "rena", videos)
    vids = {rec["source_key"]: episodes[key] for key, rec in joined(episodes, records).items()}
    for task, set_name in TASK_SETS.items():
        prompter = rena_policy.AutolabelPrompt(
            str(labels),
            inventory=inventory,
            boxes_in="image",
            annotate=True,
            state_in_prompt=True,
            seed=seed,
            tasks={task: 1.0},
        )
        for part, suffix in (("site", "toronto"), ("holdout", "holdout")):
            fits = []
            for rec in records:
                if rec["episode_index"] not in split[part] or rec["source_key"] not in vids:
                    continue
                for frame in range(0, rec["n_frames"], every):
                    data = prompter({"episode_index": rec["episode_index"], "frame_index": frame, "prompt": ""})
                    if data.get("language_only"):
                        fits.append((rec, frame, data))
            picks = [fits[i] for i in np.unique(np.linspace(0, len(fits) - 1, min(n, len(fits))).round().astype(int))]
            by_episode = {}
            for rec, frame, data in picks:
                by_episode.setdefault(rec["episode_index"], (rec, []))[1].append((frame, data))
            target = out / f"rena_{set_name}_{suffix}"
            (target / "images").mkdir(parents=True, exist_ok=True)
            jobs = [
                (i, vids[rec["source_key"]], ps, rec["fps"], target, max_side)
                for i, (rec, ps) in sorted(by_episode.items())
            ]
            write(target, [s for samples in run(task_job, jobs, workers) for s in samples])


if __name__ == "__main__":
    tyro.extras.subcommand_cli_from_dict(
        {"rena": rena, "rena_mv": rena_mv, "single": single, "multiview": multiview, "tasks": tasks}
    )
