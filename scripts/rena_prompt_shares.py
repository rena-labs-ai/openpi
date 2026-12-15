"""What a rena config's training samples teach, measured on its real labels: robot frames drawn as the data loader
draws them (evenly over the frames of the config's episodes) and prompted by its rena_policy.AutolabelPrompt, each
counted as actions only (no language target), actions with an annotation, stage only (pick_when_holding), or one of
the grounding tasks; the shares of all training samples, the VL share included. With --tune, each task's eligibility
(the share of frames it fits, drawn alone, swap's and detect's frames each counted by its category weight scale) and
the task shares that would hit the given targets of all samples.

    uv run scripts/rena_prompt_shares.py --config pi05_rena_tor_cotrain_grounding --tune overlay 0.03 swap 0.02 detect 0.01
"""

import collections
import dataclasses
import json
import pathlib

import numpy as np
import tyro

from openpi.policies import rena_policy
from openpi.training import config as _config


def kind(out: dict) -> str:
    if out.get("language_only"):
        if out["prompt"] == rena_policy.OVERLAY_PROMPT:
            return "overlay"
        return "detect" if out["prompt"].startswith("detect ") else "swap"
    if out.get("stage_only"):
        return "stage_only"
    return "annotation" if out.get("annotation") else "actions_only"


def shares(prompter: rena_policy.AutolabelPrompt, frames: list[tuple[int, int]]) -> dict[str, float]:
    counts = collections.Counter(
        kind(prompter({"episode_index": e, "frame_index": f, "prompt": ""})) for e, f in frames
    )
    return {k: v / len(frames) for k, v in sorted(counts.items())}


def main(config: str, frames: int = 20000, seed: int = 0, tune: dict[str, float] | None = None) -> None:
    train = _config.get_config(config)
    data_config = train.data.create(train.assets_dirs, train.model)
    prompter = next(t for t in data_config.repack_transforms.inputs if isinstance(t, rena_policy.AutolabelPrompt))
    lines = pathlib.Path(prompter.labels_path).read_text().splitlines()
    n_frames = {(rec := json.loads(line))["episode_index"]: rec["n_frames"] for line in lines}
    episodes = sorted(data_config.episodes or n_frames)
    starts = np.cumsum([0] + [n_frames[e] for e in episodes])
    rng = np.random.default_rng(seed)
    drawn = []
    for i in rng.integers(starts[-1], size=frames):
        k = int(np.searchsorted(starts, i, side="right")) - 1
        drawn.append((episodes[k], int(i - starts[k])))
    prompter = dataclasses.replace(prompter, seed=seed)
    robot = 1 - data_config.vl_share
    print(f"{config}: {frames} frames of {len(episodes)} episodes; robot frames {robot:.0%} of all samples")
    for k, v in shares(prompter, drawn).items():
        print(f"  {k:13s} {v:7.2%} of robot frames  {robot * v:7.2%} of all samples")
    if tune:
        tuned = {}
        # a share small enough that no frame's weight scale lifts its chance past 1, which would hide the scale
        probe = 1 / rena_policy.FRAME_WEIGHT_CAP
        for task, target in tune.items():
            fits = shares(dataclasses.replace(prompter, tasks={task: probe}), drawn).get(task, 0.0) / probe
            tuned[task] = round(target / robot / fits, 3) if fits else float("nan")
            print(f"  {task} fits {fits:.2%} of robot frames: share {tuned[task]} for {target:.1%} of all samples")
        # a task that fits too few frames for its target takes what the others leave of the one draw
        left = 1.0
        for task in sorted(tuned, key=tuned.get):
            tuned[task] = min(tuned[task], round(left, 3))
            left -= tuned[task]
        print(f"tuned tasks: {tuned}")
        for k, v in shares(dataclasses.replace(prompter, tasks=tuned), drawn).items():
            print(f"  {k:13s} {v:7.2%} of robot frames  {robot * v:7.2%} of all samples")


if __name__ == "__main__":
    tyro.cli(main)
