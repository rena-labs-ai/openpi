"""Each rena-autolabel episode's inventory moments, for the robot-frame grounding tasks (rena_policy.AutolabelPrompt's
tasks): where rena-al's multi-view labels (argus_track/dense/multiview/final/rena.jsonl, inventory names boxed by two
detectors at 0.5 fps and matched across cameras) box an object on two or more agreeing cameras, no look-alike copy of it
is in the episode, and its name needs no parenthetical to tell it from a like object. One line per episode, beside its
autolabel.jsonl:

    {"episode_index": 3, "moments": [{"frame": 50, "name": "blue plush elephant", "boxes": {"image_0": [x0, y0, x1, y1],
     ...}, "absent": ["image_1"], "graspable": true}, ...]}

Boxes are fractions of each camera's image, on the agreeing cameras. With --views, rena-al's labels of the cameras the
detectors missed (missing_view/full/labels.jsonl: one row per key, t, name and camera, "label" "box" with its "box",
"none", or null where unsure) add their boxes, and the cameras they find the object not on as "absent"; a camera in
neither is unknown, and the targets leave it out of the loss (rena_policy.views). Their rows also drop the moments
whose labels are wrong: every moment of a key and name whose agreed boxes they flag ("source label issue"), and every
moment of a robot whose camera names are swapped ("camera-swap robot", the key's first folder). A moment is not
graspable when it names a container or furniture, or the episode's place container.

    uv run scripts/prepare_rena_inventory.py --multiview MULTIVIEW/rena.jsonl \
        --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v4 --views MISSING_VIEW/full/labels.jsonl
"""

import collections
import json
import pathlib
import re

import tyro

NOT_GRASPABLE = re.compile(
    r"\b(?:box|bin|basket|bag|shelf|rack|table|desk|drawer|cabinet|hamper|bucket|tray|crate|trash can|chair|sofa|couch"
    r"|bed|door|rug)(?:es|s)?\b"
)


def source_key(key: str) -> str:
    """The episode's autolabel source_key: rena-al names the lab's and raw recordings with their folder first."""
    head, _, rest = key.partition("/")
    return rest if head in ("lab", "raw") else key


def graspable(name: str, rec: dict) -> bool:
    containers = {sk["container"].lower() for sk in rec["skills"] if sk.get("container")}
    return not NOT_GRASPABLE.search(name.lower()) and name.lower() not in containers


def inventory(multiview: list[dict], records: list[dict], views: list[dict] = ()) -> tuple[list[dict], dict[str, int]]:
    """Each episode's moments that keep two or more agreeing cameras and no look-alike, in frame order, with the views'
    labels; and how many moments the views gave a box, gave an absent camera, and dropped."""
    by_key = {rec["source_key"]: rec for rec in records}
    labels = collections.defaultdict(list)
    for v in views:
        labels[(v["key"], v["t"], v["name"])].append(v)
    wrong = {(v["key"], v["name"]) for v in views if v["why"] == "source label issue"}
    swapped = {v["key"].split("/")[0] for v in views if v["why"] == "camera-swap robot"}
    counts = dict.fromkeys(("box", "absent", "dropped"), 0)
    moments = collections.defaultdict(list)
    for row in multiview:
        rec = by_key.get(source_key(row["key"]))
        # a parenthetical tells one of several like objects apart ("purple can (right)"): no name to ask for
        if rec is None or row["lookalike"] or len(row["agree"]) < 2 or "(" in row["name"]:
            continue
        frame = round(row["t"] * rec["fps"])
        if frame >= rec["n_frames"]:
            continue
        if (row["key"], row["name"]) in wrong or row["key"].split("/")[0] in swapped:
            counts["dropped"] += 1
            continue
        boxes = {cam: row["boxes"][cam] for cam in row["agree"]}
        absent = []
        for v in labels.get((row["key"], row["t"], row["name"]), ()):
            if v["label"] == "box":
                boxes[v["cam"]] = v["box"]
            elif v["label"] == "none":
                absent.append(v["cam"])
        counts["box"] += len(boxes) > len(row["agree"])
        counts["absent"] += bool(absent)
        moments[rec["episode_index"]].append(
            {
                "frame": frame,
                "name": row["name"],
                "boxes": dict(sorted(boxes.items())),
                "absent": sorted(absent),
                "graspable": graspable(row["name"], rec),
            }
        )
    lines = [
        {"episode_index": i, "moments": sorted(ms, key=lambda m: (m["frame"], m["name"]))}
        for i, ms in sorted(moments.items())
    ]
    return lines, counts


def main(multiview: pathlib.Path, dataset: pathlib.Path, views: pathlib.Path | None = None) -> None:
    rows = [json.loads(line) for line in multiview.read_text().splitlines() if line]
    records = [json.loads(line) for line in (dataset / "meta/autolabel.jsonl").read_text().splitlines() if line]
    labels = [json.loads(line) for line in views.read_text().splitlines() if line] if views else []
    lines, counts = inventory(rows, records, labels)
    (dataset / "meta/inventory.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    n = sum(len(line["moments"]) for line in lines)
    grasp = sum(m["graspable"] for line in lines for m in line["moments"])
    print(f"{len(lines)} of {len(records)} episodes, {n} moments ({grasp} graspable) -> {dataset}/meta/inventory.jsonl")
    print(
        f"views: {counts['box']} moments gained a box, {counts['absent']} an absent camera; {counts['dropped']} dropped"
    )


if __name__ == "__main__":
    tyro.cli(main)
