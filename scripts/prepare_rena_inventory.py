"""Each rena-autolabel episode's inventory moments, for the robot-frame grounding tasks (rena_policy.AutolabelPrompt's
tasks): where rena-al's multi-view labels (argus_track/dense/multiview/final/rena.jsonl, inventory names boxed by two
detectors at 0.5 fps and matched across cameras) box an object on two or more agreeing cameras, no look-alike copy of it
is in the episode, and its name needs no parenthetical to tell it from a like object. One line per episode, beside its
autolabel.jsonl:

    {"episode_index": 3, "moments": [{"frame": 50, "name": "blue plush elephant", "boxes": {"image_0": [x0, y0, x1, y1],
     ...}, "graspable": true}, ...]}

Boxes are fractions of each camera's image, on the agreeing cameras only. A moment is not graspable when it names a
container or furniture, or the episode's place container.

    uv run scripts/prepare_rena_inventory.py --multiview MULTIVIEW/rena.jsonl \
        --dataset $HF_LEROBOT_HOME/rena/rena_autolabel_v4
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


def inventory(multiview: list[dict], records: list[dict]) -> list[dict]:
    """Each episode's moments that keep two or more agreeing cameras and no look-alike, in frame order."""
    by_key = {rec["source_key"]: rec for rec in records}
    moments = collections.defaultdict(list)
    for row in multiview:
        rec = by_key.get(source_key(row["key"]))
        # a parenthetical tells one of several like objects apart ("purple can (right)"): no name to ask for
        if rec is None or row["lookalike"] or len(row["agree"]) < 2 or "(" in row["name"]:
            continue
        frame = round(row["t"] * rec["fps"])
        if frame >= rec["n_frames"]:
            continue
        moments[rec["episode_index"]].append(
            {
                "frame": frame,
                "name": row["name"],
                "boxes": {cam: row["boxes"][cam] for cam in sorted(row["agree"])},
                "graspable": graspable(row["name"], rec),
            }
        )
    return [
        {"episode_index": i, "moments": sorted(ms, key=lambda m: (m["frame"], m["name"]))}
        for i, ms in sorted(moments.items())
    ]


def main(multiview: pathlib.Path, dataset: pathlib.Path) -> None:
    rows = [json.loads(line) for line in multiview.read_text().splitlines() if line]
    records = [json.loads(line) for line in (dataset / "meta/autolabel.jsonl").read_text().splitlines() if line]
    lines = inventory(rows, records)
    (dataset / "meta/inventory.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    n = sum(len(line["moments"]) for line in lines)
    grasp = sum(m["graspable"] for line in lines for m in line["moments"])
    print(f"{len(lines)} of {len(records)} episodes, {n} moments ({grasp} graspable) -> {dataset}/meta/inventory.jsonl")


if __name__ == "__main__":
    tyro.cli(main)
