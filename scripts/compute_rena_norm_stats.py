"""Norm stats for a rena config (config.LeRobotRenaDataConfig) from the dataset's parquet files alone, without the
videos compute_norm_stats.py decodes: the state, and the actions as the model trains on them (the joints relative to
the command the step before, the gripper absolute), one set of stats per step of the chunk, over the config's train
split. Quantiles are exact. The stats are kept in openpi's cache, keyed by everything they are computed from, so a
config or commit that changes none of it copies them instead. Beside them, COVERED lists the episodes of each repo they
were taken over. It takes train.py's arguments:

    uv run scripts/compute_rena_norm_stats.py pi05_rena_grounding_ch --exp-name=x --data.repo-ids lab/a_ch deployment/r1_ch
"""

from collections.abc import Sequence
import hashlib
import inspect
import json
import pathlib
import tempfile

import numpy as np
import pandas as pd

import openpi.policies.rena_policy as rena_policy
import openpi.shared.download as download
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.transforms as _transforms


def chunks(state: np.ndarray, action: np.ndarray, horizon: int, lookback: int) -> np.ndarray:
    """Each frame's action sequence as LeRobotDataset gives it: clamped to the episode, so it repeats the last step."""
    idx = np.clip(np.arange(len(state))[:, None] + np.arange(-lookback, horizon)[None], 0, len(state) - 1)
    return action[idx]


def model_view(state: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The state and actions the model sees, through the config's own transforms."""
    data = rena_policy.AnchorOnCommand()(
        rena_policy.SplitPrevAction()({"observation.state": state, "actions": actions})
    )
    out = _transforms.DeltaActions(_transforms.make_bool_mask(6, -1))(
        {"state": data["observation.state"], "actions": np.array(data["actions"], dtype=np.float32)}
    )
    return out["state"], out["actions"]


def stats(x: np.ndarray, axis) -> normalize.NormStats:
    return normalize.NormStats(
        mean=x.mean(axis), std=x.std(axis), q01=np.quantile(x, 0.01, axis=axis), q99=np.quantile(x, 0.99, axis=axis)
    )


def cache_key(config: _config.TrainConfig, data_config: _config.DataConfig, files: list[pathlib.Path]) -> str:
    """What the stats depend on: the episodes' parquet files, the split, the action chunking, and the code
    that turns them into the model's view."""
    parts = {
        "files": [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files],
        "horizon": config.model.action_horizon,
        "lookback": data_config.action_lookback,
        "code": [
            pathlib.Path(__file__).read_text(),
            *(inspect.getsource(c) for c in (rena_policy.SplitPrevAction, rena_policy.AnchorOnCommand)),
            inspect.getsource(_transforms.DeltaActions),
        ],
    }
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def compute(config: _config.TrainConfig, data_config: _config.DataConfig, files: list[pathlib.Path]) -> dict:
    states, actions = [], []
    for f in files:
        episode = pd.read_parquet(f, columns=["observation.state", "action"])
        s, a = np.stack(episode["observation.state"]), np.stack(episode["action"])
        st, ac = model_view(s, chunks(s, a, config.model.action_horizon, data_config.action_lookback))
        states.append(st)
        actions.append(ac)
    state, action = np.concatenate(states), np.concatenate(actions)
    print(f"{len(states)} episodes, {len(state)} frames, actions {action.shape[1:]}")
    return {"state": stats(state, 0), "actions": stats(action, 0)}


COVERED = "repo_episodes.json"


def episode_files(repo_dir: pathlib.Path, episodes: Sequence[int]) -> list[pathlib.Path]:
    keep = set(episodes)
    return [f for f in sorted((repo_dir / "data").rglob("episode_*.parquet")) if int(f.stem.split("_")[1]) in keep]


def main(config: _config.TrainConfig) -> None:
    from lerobot.common.constants import HF_LEROBOT_HOME

    data_config = config.data.create(pathlib.Path(tempfile.mkdtemp()), config.model)
    if not data_config.repo_episodes:
        raise SystemExit(f"{config.name} lists no repo here with a labelled train episode to take stats over")
    files = [
        f
        for repo, episodes in data_config.repo_episodes.items()
        for f in episode_files(HF_LEROBOT_HOME / repo, episodes)
    ]
    cached = download.get_cache_dir() / "rena_norm_stats" / cache_key(config, data_config, files)
    if (cached / "norm_stats.json").exists():
        norm = normalize.load(cached)
        print(f"norm stats from {cached}")
    else:
        norm = compute(config, data_config, files)
        normalize.save(cached, norm)
    out = config.assets_dirs / data_config.asset_id
    normalize.save(out, norm)
    (out / COVERED).write_text(json.dumps(data_config.repo_episodes))
    print(f"-> {out}")


if __name__ == "__main__":
    main(_config.cli())
