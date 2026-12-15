"""Norm stats for a rena config (config.LeRobotRenaDataConfig) from the dataset's parquet files alone, without the
videos compute_norm_stats.py decodes: the state, and the actions as the model trains on them (relative to the
config's anchor, the gripper absolute), over the config's split. The actions get one set of stats over all steps of a
chunk, or one per step (action_norm "per_timestep"). Quantiles are exact. The stats are kept in openpi's cache, keyed by
everything they are computed from, so a config or commit that changes none of it copies them instead.

    uv run scripts/compute_rena_norm_stats.py --config-name pi05_rena_ho_nobox
"""

import hashlib
import inspect
import json
import pathlib
import tempfile

import numpy as np
import pandas as pd
import tyro

import openpi.models.pi0_config as pi0_config
import openpi.policies.rena_policy as rena_policy
import openpi.shared.download as download
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.transforms as _transforms


def chunks(state: np.ndarray, action: np.ndarray, horizon: int, lookback: int) -> np.ndarray:
    """Each frame's action sequence as LeRobotDataset gives it: clamped to the episode, so it repeats the last step."""
    idx = np.clip(np.arange(len(state))[:, None] + np.arange(-lookback, horizon)[None], 0, len(state) - 1)
    return action[idx]


def model_view(state: np.ndarray, actions: np.ndarray, anchor: str) -> tuple[np.ndarray, np.ndarray]:
    """The state and actions the model sees, through the config's own transforms."""
    data = {"observation.state": state, "actions": actions}
    if anchor == "command":
        data = rena_policy.AnchorOnCommand()(rena_policy.SplitPrevAction()(data))
    out = _transforms.DeltaActions(_transforms.make_bool_mask(6, -1))(
        {"state": data["observation.state"], "actions": np.array(data["actions"], dtype=np.float32)}
    )
    return out["state"], out["actions"]


def stats(x: np.ndarray, axis) -> normalize.NormStats:
    return normalize.NormStats(
        mean=x.mean(axis), std=x.std(axis), q01=np.quantile(x, 0.01, axis=axis), q99=np.quantile(x, 0.99, axis=axis)
    )


def cache_key(config: _config.TrainConfig, data_config: _config.DataConfig, files: list[pathlib.Path]) -> str:
    """What the stats depend on: the episodes' parquet files, the split, the action chunking and anchor, and the code
    that turns them into the model's view."""
    factory = config.data
    parts = {
        "files": [(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files],
        "horizon": config.model.action_horizon,
        "lookback": data_config.action_lookback,
        "anchor": factory.anchor,
        "action_norm": factory.action_norm,
        "prompt_state": factory.prompt_state,
        "fast": fast_stats(config),
        "code": [
            pathlib.Path(__file__).read_text(),
            *(inspect.getsource(c) for c in (rena_policy.SplitPrevAction, rena_policy.AnchorOnCommand)),
            inspect.getsource(_transforms.DeltaActions),
        ],
    }
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def fast_stats(config: _config.TrainConfig) -> bool:
    model = config.model
    return isinstance(model, pi0_config.Pi0Config) and bool(model.language_targets and model.fast_targets)


def compute(config: _config.TrainConfig, data_config: _config.DataConfig, files: list[pathlib.Path]) -> dict:
    factory = config.data
    states, actions, measured = [], [], []
    for f in files:
        episode = pd.read_parquet(f, columns=["observation.state", "action"])
        s, a = np.stack(episode["observation.state"]), np.stack(episode["action"])
        st, ac = model_view(s, chunks(s, a, config.model.action_horizon, data_config.action_lookback), factory.anchor)
        states.append(st)
        actions.append(ac)
        measured.append(s)
    state, action = np.concatenate(states), np.concatenate(actions)
    per_step = factory.action_norm == "per_timestep"
    norm = {
        "state": stats(state, 0),
        "actions": stats(action, 0) if per_step else stats(action.reshape(-1, action.shape[-1]), 0),
    }
    if factory.prompt_state == "measured":  # the prompt's state is the measured joints, as recorded
        norm["prompt_state"] = stats(np.concatenate(measured), 0)
    if fast_stats(config):
        norm["fast_actions"] = stats(action.reshape(-1, action.shape[-1]), 0)
    print(f"{len(states)} episodes, {len(state)} frames, actions {action.shape[1:]} ({factory.action_norm})")
    return norm


def main(config_name: str, out_dir: pathlib.Path | None = None) -> None:
    config = _config.get_config(config_name)
    factory = config.data
    data_config = factory.create(pathlib.Path(tempfile.mkdtemp()), config.model)
    files = sorted((factory.dataset_dir / "data").rglob("episode_*.parquet"))
    if data_config.episodes is not None:
        keep = set(data_config.episodes)
        files = [f for f in files if int(f.stem.split("_")[1]) in keep]
    cached = download.get_cache_dir() / "rena_norm_stats" / cache_key(config, data_config, files)
    if (cached / "norm_stats.json").exists():
        norm = normalize.load(cached)
        print(f"norm stats from {cached}")
    else:
        norm = compute(config, data_config, files)
        normalize.save(cached, norm)
    out = out_dir or config.assets_dirs / data_config.asset_id
    normalize.save(out, norm)
    print(f"-> {out}")


if __name__ == "__main__":
    tyro.cli(main)
