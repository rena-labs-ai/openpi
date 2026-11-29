"""Vision-language datasets for co-training (training.vl_data) from Pantheon's released Argus annotations of other
robots' and people's manipulation (https://pantheon.inc/blog/argus, labels CC BY 4.0), as TRI co-trains on annotated
human video: one frame a second, the instruction for the task under way as the prompt, and as the target what each hand
or gripper is doing then, phrased as rena's own annotations phrase argus's phases (rena_policy.annotation):

    prompt: Take the power strips out of the box and lay them on the table.
    target: both hands lower and align strip: second extracted power strip, beside first strip

The episodes come as the board serves them (an annotation and a video per camera, fetched by rena-al's
argus_download.py). An episode with a high-severity data issue is left out, and one in twenty (by crc32 of its id) is
held out whole into OUT/val, for scoring the target's cross-entropy on episodes training never saw.

    uv run scripts/prepare_argus_data.py --dataset-dir ~/vl-data/argus/openaoe --out $HF_LEROBOT_HOME/vl/argus_openaoe
"""

from concurrent.futures import ProcessPoolExecutor
import json
import pathlib
import random
import zlib

import av
import tqdm
import tyro

# Argus describes these rigs' actors as grippers; human ego video as hands.
HANDS = {"ego_head"}


def phrase(event: dict) -> str:
    """One event as rena's annotations phrase an argus phase: "action: object, destination", the object left out where
    the action already names it."""
    verb = event["verb_class"].strip()
    verb = verb[0].lower() + verb[1:] if verb[1:2].islower() else verb
    obj = (event.get("object") or "").strip()
    dest = (event.get("carry_phase") or "").removeprefix("->").strip()
    text = verb + (f": {obj}" if obj and obj.lower() not in verb.lower() else "")
    return text + (f", {dest}" if dest else "")


def target_at(events: list[dict], t: float, actor: str) -> str:
    """What each arm is doing at t s ("both" alone when one event moves both), with idle events that touch nothing left
    out; empty when nothing is."""
    by_arm = {}
    for ev in events:
        if ev["t_s"] <= t < ev["end_s"] and not (ev.get("contribution") == "idle" and not ev.get("object")):
            by_arm.setdefault(ev["arm"], ev)
    arms = ["both"] if "both" in by_arm else [a for a in ("left", "right") if a in by_arm]
    names = {"both": f"both {actor}s", "left": f"left {actor}", "right": f"right {actor}"}
    return "; ".join(f"{names[a]} {phrase(by_arm[a])}" for a in arms)


def prompts_at(ep: dict, t: float) -> list[str]:
    """The instructions that fit t: the task segment under way, the episode's instruction variants, and, for robots,
    the episode prompt (for human video it describes the clip in the past tense rather than instructing)."""
    tasks = [x["task"] for x in ep.get("tasks") or [] if x["start_s"] <= t < (x.get("end_s") or float("inf"))]
    variants = [v if isinstance(v, str) else v.get("text", "") for v in ep.get("instruction_variants") or []]
    own = [ep["episode_prompt"]] if ep.get("episode_prompt") and ep.get("_rig") not in HANDS else []
    return [p.strip() for p in tasks + variants + own if p and p.strip()]


def episode_samples(args: tuple[pathlib.Path, dict, pathlib.Path, int, int]) -> list[dict]:
    """One sample a second (at each second's middle) with a target, its camera drawn per sample; frames decoded once
    per camera and saved under out/images."""
    dataset_dir, row, out, max_side, seed = args
    ep = json.loads((dataset_dir / "ep" / row["file"]).read_text())
    cams = row.get("_media") or {}
    if not cams or any(d.get("severity") == "high" for d in ep.get("data_issues") or []):
        return []
    rng = random.Random(f"{seed}/{row['file']}")
    actor = "hand" if ep.get("_rig") in HANDS else "gripper"
    wanted = {}
    for second in range(int(ep["duration_s"])):
        t = second + 0.5
        target, prompts = target_at(ep["event_labels"], t, actor), prompts_at(ep, t)
        if target and prompts:
            wanted.setdefault(rng.choice(sorted(cams)), []).append((t, rng.choice(prompts), target))
    samples = []
    stem = row["file"].removesuffix(".json")
    for cam, todo in wanted.items():
        todo.sort()
        with av.open(str(dataset_dir / cams[cam])) as container:
            stream = container.streams.video[0]
            i = 0
            for frame in container.decode(stream):
                while i < len(todo) and frame.time is not None and frame.time >= todo[i][0]:
                    t, prompt, target = todo[i]
                    name = f"{stem}_{cam}_{t:.1f}.jpg"
                    image = frame.to_image()
                    image.thumbnail((max_side, max_side))
                    image.save(out / "images" / name, quality=90)
                    samples.append(
                        {"image": f"images/{name}", "prompt": prompt, "target": target, "episode": stem, "t": t}
                    )
                    i += 1
                if i == len(todo):
                    break
    return samples


def main(dataset_dir: pathlib.Path, out: pathlib.Path, max_side: int = 448, seed: int = 0, workers: int = 16) -> None:
    rows = json.loads((dataset_dir / "list.json").read_text())
    (out / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(dataset_dir, row, out, max_side, seed) for row in rows]
    train, val = [], []
    with ProcessPoolExecutor(workers) as ex:
        for row, samples in zip(rows, tqdm.tqdm(ex.map(episode_samples, jobs), total=len(rows)), strict=True):
            (val if zlib.crc32(row["file"].encode()) % 20 == 0 else train).extend(samples)
    (out / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in train))
    (out / "val").mkdir(exist_ok=True)
    (out / "val" / "samples.jsonl").write_text(
        "".join(json.dumps(s | {"image": f"../{s['image']}"}) + "\n" for s in val)
    )
    print(f"{len(train)} samples, {len(val)} held out -> {out}")


if __name__ == "__main__":
    tyro.cli(main)
