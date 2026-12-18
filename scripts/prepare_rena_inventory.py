"""Each rena-autolabel episode's inventory moments, for the robot-frame grounding tasks (rena_policy.AutolabelPrompt's
tasks): where its recording's inventory.json in the label store (LABELS/<robot>/<recording>/, rena-autolabel's
inventory stage: inventory names boxed by two detectors at 0.5 fps and matched across cameras) boxes an object on two
or more agreeing cameras, no look-alike copy of it is in the recording, and its name needs no parenthetical to tell it
from a like object. One line per episode, beside its autolabel.jsonl:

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

    uv run scripts/prepare_rena_inventory.py --labels LABELS --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v6 \
        --out inventory_views.jsonl
"""

import collections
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


def source_key(key: str) -> str:
    """The episode's autolabel source_key: rena-al names the lab's and raw recordings with their folder first."""
    head, _, rest = key.partition("/")
    return rest if head in ("lab", "raw") else key


def recording(key: str) -> tuple[str, str]:
    """The recording's label folder, <robot>/<recording>, from its source_key or rena-al's key: the first and last
    parts, a lab recording's source_key, which names no robot, under lab/."""
    parts = key.split("/") if "/" in key else ["lab", key]
    return parts[0], parts[-1]


def inventories(labels: pathlib.Path, keys: list[str]) -> dict[str, dict]:
    """Each key's inventory.json in the label store, by key; a recording without one is left out."""
    paths = {key: labels.joinpath(*recording(key), "inventory.json") for key in keys}
    return {key: json.loads(path.read_text()) for key, path in paths.items() if path.exists()}


def graspable(name: str, rec: dict) -> bool:
    containers = {sk["container"].lower() for sk in rec["skills"] if sk.get("container")}
    return not NOT_GRASPABLE.search(name.lower()) and name.lower() not in containers


class ViewLabels:
    """The inventories' labels of the cameras the agreement left out, by moment, and the moments they drop: a recording
    and name whose agreed boxes they flag, and a robot whose camera names are swapped."""

    def __init__(self, inventories: dict[str, dict]):
        self._labels = collections.defaultdict(list)
        self._wrong, self._swapped = set(), set()
        for key, inv in inventories.items():
            for v in inv["views"]:
                self._labels[(key, v["t"], v["name"])].append(v)
                if v["why"] == "source label issue":
                    self._wrong.add((key, v["name"]))
                elif v["why"] == "camera-swap robot":
                    self._swapped.add(recording(key)[0])

    def dropped(self, key: str, name: str) -> bool:
        return (key, name) in self._wrong or recording(key)[0] in self._swapped

    def join(self, key: str, t: float, name: str, boxes: dict) -> tuple[dict, list[str]]:
        """The moment's boxes with those its labels add, and the cameras its labels find the object not on."""
        boxes, absent = dict(boxes), []
        for v in self._labels.get((key, t, name), ()):
            if v["label"] == "box":
                boxes[v["cam"]] = v["box"]
            elif v["label"] == "none":
                absent.append(v["cam"])
        return boxes, absent


def inventory(records: list[dict], inventories: dict[str, dict]) -> tuple[list[dict], dict[str, int]]:
    """Each episode's moments that keep two or more agreeing cameras and no look-alike, in frame order, with the views'
    labels, from its recording's inventory by source_key; and how many moments the views gave a box, gave an absent
    camera, and dropped."""
    labels = ViewLabels(inventories)
    counts = dict.fromkeys(("box", "absent", "dropped"), 0)
    moments = collections.defaultdict(list)
    for rec in records:
        key = rec["source_key"]
        inv = inventories.get(key)
        if inv is None:
            continue
        box = {(b["t"], b["cam"], b["name"]): b["box"] for b in inv["boxes"]}
        for m in inv["moments"]:
            # a parenthetical tells one of several like objects apart ("purple can (right)"): no name to ask for
            if m["name"] in inv["lookalikes"] or len(m["agree"]) < 2 or "(" in m["name"]:
                continue
            frame = round(m["t"] * rec["fps"])
            if frame >= rec["n_frames"]:
                continue
            if labels.dropped(key, m["name"]):
                counts["dropped"] += 1
                continue
            agreed = {cam: box[(m["t"], cam, m["name"])] for cam in m["agree"]}
            boxes, absent = labels.join(key, m["t"], m["name"], agreed)
            counts["box"] += len(boxes) > len(agreed)
            counts["absent"] += bool(absent)
            moments[rec["episode_index"]].append(
                {
                    "frame": frame,
                    "name": m["name"],
                    "boxes": dict(sorted(boxes.items())),
                    "absent": sorted(absent),
                    "graspable": graspable(m["name"], rec),
                }
            )
    lines = [
        {"episode_index": i, "moments": sorted(ms, key=lambda m: (m["frame"], m["name"]))}
        for i, ms in sorted(moments.items())
    ]
    return lines, counts


def main(labels: pathlib.Path, dataset: pathlib.Path, out: str = "inventory.jsonl") -> None:
    records = [json.loads(line) for line in (dataset / "meta/autolabel.jsonl").read_text().splitlines() if line]
    invs = inventories(labels, [rec["source_key"] for rec in records])
    lines, counts = inventory(records, invs)
    lines = weigh(lines)
    (dataset / "meta" / out).write_text("".join(json.dumps(line) + "\n" for line in lines))
    n = sum(len(line["moments"]) for line in lines)
    grasp = sum(m["graspable"] for line in lines for m in line["moments"])
    print(f"{len(lines)} of {len(records)} episodes, {n} moments ({grasp} graspable) -> {dataset}/meta/{out}")
    print(f"{len(records) - len(invs)} episodes have no inventory.json in {labels}")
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
