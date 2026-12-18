"""Each rena-autolabel episode's inventory moments, for the robot-frame grounding tasks (rena_policy.AutolabelPrompt's
tasks): where its recording's inventory.json in the label store (LABELS/<robot>/<recording>/, rena-autolabel's
inventory stage: inventory names boxed by two detectors at 0.5 fps and matched across cameras) boxes an object on two
or more agreeing cameras, no look-alike copy of it is in the recording, and its name needs no parenthetical to tell it
from a like object. A record whose source_key starts with raw/ or lab/ is left out (V6_UNJOINED_FOLDERS). One line per
episode, beside its autolabel.jsonl:

    {"episode_index": 3, "moments": [{"frame": 50, "name": "blue plush elephant", "boxes": {"image_0": [x0, y0, x1, y1],
     ...}, "absent": ["image_1"], "graspable": true, "category": "plush", "weight": 0.49}, ...]}

Boxes are fractions of each camera's image, on the agreeing cameras. The file's reviewed labels of the cameras the
agreement left out ("views": one per t, name and camera, "label" "box" with its "box", "none", or null where unsure)
add their boxes, and the cameras they find the object not on as "absent"; a camera in neither is unknown, and the
targets leave it out of the loss (rena_policy.views). Their "why" also drops the moments whose labels are wrong: every
moment of a recording and name whose agreed boxes they flag ("source label issue"), and every moment of a robot whose
camera names are swapped ("camera-swap robot"). A moment is not graspable when it names a container or furniture, or
the episode's place container.

Each moment also has its object's "category" (category: "trash can", "plush", or the name's last word, a plural made
singular) and "weight", which rena_policy's grounding tasks draw moments by: 1/sqrt of the category's share of the
moments as frames and their moments are drawn evenly, scaled so that the mean over moment frames of their moments'
mean weight, capped at rena_policy.FRAME_WEIGHT_CAP, is 1. Rare objects are asked about more often, and detect, which
scales a frame's chance by that capped mean, asks about as many frames as before.

    uv run scripts/prepare_rena_inventory.py --labels LABELS --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v6
"""

import collections
from collections.abc import Iterable
import json
import pathlib
import re

import tyro

from openpi.policies.rena_policy import FRAME_WEIGHT_CAP

NOT_GRASPABLE = re.compile(
    r"\b(?:box|bin|basket|bag|shelf|rack|table|desk|drawer|cabinet|hamper|bucket|tray|crate|trash can|chair|sofa|couch"
    r"|bed|door|rug)(?:es|s)?\b"
)


# Names of one kind of object whose last word does not say which: matched as whole words anywhere in the name.
KINDS = {
    "trash can": "trash can",
    "plush": "plush",
    "stuffed animal": "plush",
    "stuffed toy": "plush",
    "teddy bear": "plush",
}


def categories(names: set[str]) -> dict[str, str]:
    """Each name's object category: the kind KINDS gives a phrase in it, or else its last word, without a plural "s"
    where another name ends in the singular ("green slippers" and "slipper", but "pint glass")."""
    last = {name: name.lower().split()[-1] for name in names}
    singular = set(last.values())
    out = {}
    for name in names:
        kind = next((k for phrase, k in KINDS.items() if f" {phrase} " in f" {name.lower()} "), None)
        word = last[name]
        out[name] = kind or (word[:-1] if word.endswith("s") and word[:-1] in singular else word)
    return out


def _frames(lines: list[dict]) -> list[list[dict]]:
    """The moments of each episode's frame that has any."""
    frames = collections.defaultdict(list)
    for line in lines:
        for m in line["moments"]:
            frames[(line["episode_index"], m["frame"])].append(m)
    return list(frames.values())


def category_mix(lines: list[dict], *, weighted: bool = False, key: str = "category") -> dict:
    """Each category's (or other key's) share of the moments detect asks about, most first: frames drawn evenly and one
    of their moments evenly, or weighted, as the grounding tasks draw them by weight."""
    mix = collections.Counter()
    for moments in _frames(lines):
        weights = [m["weight"] if weighted else 1.0 for m in moments]
        scale = min(FRAME_WEIGHT_CAP, sum(weights) / len(weights)) if weighted else 1.0
        for m, w in zip(moments, weights, strict=True):
            mix[m[key]] += scale * w / sum(weights)
    total = sum(mix.values())
    return {k: v / total for k, v in mix.most_common()}


def weigh(lines: list[dict]) -> list[dict]:
    """The lines with each moment's category and weight (the module docstring)."""
    cats = categories({m["name"] for line in lines for m in line["moments"]})
    lines = [line | {"moments": [m | {"category": cats[m["name"]]} for m in line["moments"]]} for line in lines]
    raw = {k: share**-0.5 for k, share in category_mix(lines).items()}
    frames = [sum(raw[m["category"]] for m in ms) / len(ms) for ms in _frames(lines)]

    def mean_scale(c: float) -> float:
        return sum(min(FRAME_WEIGHT_CAP, c * r) for r in frames) / len(frames)

    # every frame scales by at least 1 at hi, and the mean scale grows with c
    lo, hi = 0.0, 1 / min(frames)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_scale(mid) < 1 else (lo, mid)
    return [
        line | {"moments": [m | {"weight": round(hi * raw[m["category"]], 4)} for m in line["moments"]]}
        for line in lines
    ]


def recording(key: str) -> tuple[str, str]:
    """The recording's label folder, <robot>/<recording>, from its source_key or rena-al's key: the first and last
    parts, so a raw recording's is under raw/, and a lab recording's source_key, which names no robot, under lab/."""
    parts = key.split("/") if "/" in key else ["lab", key]
    return parts[0], parts[-1]


def robot(key: str) -> str | None:
    """The robot that made the recording, from its source_key or rena-al's key; None for the lab's, which name none."""
    parts = key.removeprefix("raw/").split("/")
    return parts[0] if len(parts) > 1 and parts[0] != "lab" else None


V6_UNJOINED_FOLDERS = ("raw", "lab")


def by_recording(records: list[dict]) -> dict[tuple[str, str], dict]:
    """The records by recording, less those whose source_key starts with one of V6_UNJOINED_FOLDERS, printing how
    many; two records of one recording raise ValueError."""
    kept = [rec for rec in records if rec["source_key"].split("/")[0] not in V6_UNJOINED_FOLDERS]
    print(f"{len(records) - len(kept)} of {len(records)} records left out: their source_key starts with raw/ or lab/")
    out = {recording(rec["source_key"]): rec for rec in kept}
    if len(out) < len(kept):
        raise ValueError("two records share a recording")
    return out


def inventories(labels: pathlib.Path, records: Iterable[dict]) -> dict[str, dict]:
    """Each record's inventory.json in the label store, by source_key. One made from another argus run than the
    record's is left out, and how many is printed; a missing one, or none read, raises FileNotFoundError."""
    out, missing, stale = {}, 0, 0
    for rec in records:
        path = labels.joinpath(*recording(rec["source_key"]), "inventory.json")
        if not path.exists():
            missing += 1
        elif (inv := json.loads(path.read_text()))["argus_run"] != rec["argus_run"]:
            stale += 1
        else:
            out[rec["source_key"]] = inv
    if missing:
        raise FileNotFoundError(f"{missing} records have no inventory.json in {labels}")
    if not out:
        raise FileNotFoundError(f"no inventory.json in {labels} is from its record's argus run")
    print(f"{stale} records have an inventory.json from another argus run: left out")
    return out


def moments(inv: dict) -> dict[tuple[float, str], dict]:
    """Each (t, name) a recording's inventory boxes, as {"found": {camera: box}, "agree": [camera], "added": {camera:
    box}, "absent": [camera], "wrong": bool}: every camera the detectors boxed it on and those that agree on it (none
    with a look-alike in the recording); then from the reviewed labels of the cameras the agreement left out ("views",
    none in a file the inventory stage made), the boxes they add, the cameras they find it not on, and whether they
    flag its name's agreed boxes ("source label issue"). Which names to ask for is left to each script, as v6 left it:
    inventory() leaves out a parenthetical, prepare_dense_data.py's askable() also a numbered copy."""
    views = inv.get("views", ())
    wrong = {v["name"] for v in views if v["why"] == "source label issue"}
    out = {}
    for b in inv["boxes"]:
        m = out.setdefault(
            (b["t"], b["name"]), {"found": {}, "agree": [], "added": {}, "absent": [], "wrong": b["name"] in wrong}
        )
        m["found"][b["cam"]] = b["box"]
    for row in inv["moments"]:
        if row["name"] not in inv["lookalikes"]:
            out[(row["t"], row["name"])]["agree"] = row["agree"]
    for v in views:
        m = out.get((v["t"], v["name"]))
        if m is None:
            continue
        if v["label"] == "box":
            m["added"][v["cam"]] = v["box"]
        elif v["label"] == "none":
            m["absent"].append(v["cam"])
    return out


def swapped_robots(inventories: dict[str, dict]) -> set[str]:
    """The robots whose camera names are swapped: those of the recordings a view flags ("camera-swap robot")."""
    flagged = (
        key for key, inv in inventories.items() if any(v["why"] == "camera-swap robot" for v in inv.get("views", ()))
    )
    return {robot(key) for key in flagged} - {None}


def graspable(name: str, rec: dict) -> bool:
    containers = {sk["container"].lower() for sk in rec["skills"] if sk.get("container")}
    return not NOT_GRASPABLE.search(name.lower()) and name.lower() not in containers


def inventory(records: list[dict], inventories: dict[str, dict]) -> tuple[list[dict], dict[str, int]]:
    """Each episode's moments that keep two or more agreeing cameras and no look-alike, in frame order, with the views'
    labels, from its record's inventory by source_key; and how many moments the views gave a box, gave an absent
    camera, and dropped: those whose name they flag, and every moment of a robot whose camera names are swapped."""
    swapped = swapped_robots(inventories)
    counts = dict.fromkeys(("box", "absent", "dropped"), 0)
    by_episode = collections.defaultdict(list)
    for rec in records:
        key = rec["source_key"]
        if key not in inventories:
            continue
        for (t, name), m in moments(inventories[key]).items():
            # a parenthetical tells one of several like objects apart ("purple can (right)"): no name to ask for
            if len(m["agree"]) < 2 or "(" in name:
                continue
            frame = round(t * rec["fps"])
            if frame >= rec["n_frames"]:
                continue
            if m["wrong"] or robot(key) in swapped:
                counts["dropped"] += 1
                continue
            boxes = {cam: m["found"][cam] for cam in m["agree"]} | m["added"]
            counts["box"] += len(boxes) > len(m["agree"])
            counts["absent"] += bool(m["absent"])
            by_episode[rec["episode_index"]].append(
                {
                    "frame": frame,
                    "name": name,
                    "boxes": dict(sorted(boxes.items())),
                    "absent": sorted(m["absent"]),
                    "graspable": graspable(name, rec),
                }
            )
    lines = [
        {"episode_index": i, "moments": sorted(ms, key=lambda m: (m["frame"], m["name"]))}
        for i, ms in sorted(by_episode.items())
    ]
    return lines, counts


def main(labels: pathlib.Path, dataset: pathlib.Path, out: str = "inventory_views.jsonl") -> None:
    records = [json.loads(line) for line in (dataset / "meta/autolabel.jsonl").read_text().splitlines() if line]
    joined = list(by_recording(records).values())
    lines, counts = inventory(joined, inventories(labels, joined))
    lines = weigh(lines)
    (dataset / "meta" / out).write_text("".join(json.dumps(line) + "\n" for line in lines))
    n = sum(len(line["moments"]) for line in lines)
    grasp = sum(m["graspable"] for line in lines for m in line["moments"])
    print(f"{len(lines)} of {len(records)} episodes, {n} moments ({grasp} graspable) -> {dataset}/meta/{out}")
    print(
        f"views: {counts['box']} moments gained a box, {counts['absent']} an absent camera; {counts['dropped']} dropped"
    )
    print_mix(lines)


def print_mix(lines: list[dict]) -> None:
    """The not graspable moments' (containers and furniture) and the ten commonest categories' shares of detect's
    moments, drawn evenly and by weight; and those categories' weights."""
    for weighted in (False, True):
        mix = category_mix(lines, weighted=weighted)
        held = category_mix(lines, weighted=weighted, key="graspable").get(False, 0.0)
        top = ", ".join(f"{k} {v:.1%}" for k, v in list(mix.items())[:10])
        print(f"{'by weight' if weighted else 'evenly'}: not graspable {held:.1%}; {top}")
    weights = {m["category"]: m["weight"] for line in lines for m in line["moments"]}
    print("weights: " + ", ".join(f"{k} {weights[k]:.2f}" for k in list(category_mix(lines))[:10]))


if __name__ == "__main__":
    tyro.cli(main)
