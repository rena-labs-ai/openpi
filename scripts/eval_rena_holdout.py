"""Score a rena checkpoint on rena_split's holdout (training.holdout): the absolute joint targets it predicts against
the commanded ones, per step of the chunk, with the checkpoint's norm stats and the same flow noise for every model.

    uv run scripts/eval_rena_holdout.py --config-name pi05_rena_cotrain_grounding_mv_picktail_v6 \
        --checkpoint checkpoints/pi05_rena_cotrain_grounding_mv_picktail_v6/run/40999 --out run.json

A _ch config names its repos: --repo-ids deployment/r1_ch lab/a_ch.
"""

import dataclasses
import json
import math
import pathlib

import jax.numpy as jnp
import tyro

import openpi.models.model as _model
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.holdout as _holdout


def main(
    config_name: str,
    checkpoint: pathlib.Path,
    out: pathlib.Path,
    max_frames: int | None = 512,
    seed: int = 0,
    batch_size: int = 32,
    num_steps: int = 10,
    repo_ids: tuple[str, ...] = (),
) -> None:
    config = _config.get_config(config_name)
    if repo_ids:
        config = dataclasses.replace(config, data=dataclasses.replace(config.data, repo_ids=repo_ids))
    asset_id = config.data.create(config.assets_dirs, config.model).asset_id
    norm_stats = _checkpoints.load_norm_stats(checkpoint / "assets", asset_id)
    holdout = _holdout.load(config, norm_stats, batch_size=batch_size, max_frames=max_frames, seed=seed)
    if holdout is None:
        raise SystemExit(f"the holdout has fewer frames than one batch of {batch_size}")
    model = config.model.load(_model.restore_params(checkpoint / "params", dtype=jnp.bfloat16))
    sample_actions = nnx_utils.module_jit(model.sample_actions)
    got = holdout.predict(lambda r, b: sample_actions(r, _model.Observation.from_dict(b), num_steps=num_steps), seed)
    res = {
        "config": config_name,
        "checkpoint": str(checkpoint),
        "seed": seed,
        "num_steps": num_steps,
        **holdout.report(got),
    }
    out.write_text(json.dumps(_nan_to_none(res), indent=1, allow_nan=False))
    a = res["all"]
    print(
        f"{a['n']} frames: joint MAE {a['joint_mae']:.4f} rad over the chunk; gripper {a['gripper_mae']:.3f} -> {out}"
    )


def _nan_to_none(x):
    if isinstance(x, dict):
        return {k: _nan_to_none(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_nan_to_none(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


if __name__ == "__main__":
    tyro.cli(main)
