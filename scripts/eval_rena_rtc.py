"""Real-time chunking on rena_split's holdout: how a chunk sampled while the last one plays joins it.

For pairs of held-out frames t0 and t1 = t0 + s of one episode: chunk A is sampled at t0. By t1 the arm has played A's
first s steps, so chunk B is sampled at t1 anchored on A's command there, plain or guided by the rest of A
(Pi0.sample_actions_realtime_and_stage) for an assumed delay. The reply lands d steps after t1: the arm plays A up to
step s + d - 1, then B from step d. For each assumed delay and each actual d, this scores the jump between them,
|B[d] - A[s + d]|, against the recorded commands' motion in a step, and the steps of B played before the next chunk
(d to d + s) against the recorded commands. "keep A" plays A on for those steps, never switching.

Both frames get the deployed prompt: the skill with its target's boxes held from the skill's command, as StaticBoxes
holds them. The model is built as the server builds it (load_bf16).

    uv run scripts/eval_rena_rtc.py --config-name pi05_rena_cotrain_grounding_mv_picktail \
        --checkpoint ~/scratch/ckpts/v4_cotrain_grounding_mv_picktail/29000 --out rtc.json
"""

import dataclasses
import json
import pathlib

from autolabel_prompts import Mix
import jax
import jax.numpy as jnp
import numpy as np
import tyro

import openpi.models.model as _model
import openpi.policies.policy_config as _policy_config
import openpi.policies.rena_policy as rena_policy
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms

DEPLOYED = Mix(task=0.0, skill=0.0, boxes=1.0, nameless=0.0, class_names=0.0, deploy=1.0)


def main(
    config_name: str,
    checkpoint: pathlib.Path,
    out: pathlib.Path,
    pairs: int = 512,
    execute_horizon: int = 10,
    assumed_delays: tuple[int, ...] = (4, 8, 12, 16),
    delays: tuple[int, ...] = (2, 4, 6, 8, 10, 12, 14, 16, 20),
    max_guidance_weight: float = 5.0,
    batch_size: int = 16,
    seed: int = 0,
) -> None:
    config = _config.get_config(config_name)
    data_config = dataclasses.replace(config.data, split="holdout").create(config.assets_dirs, config.model)
    norm_stats = _checkpoints.load_norm_stats(checkpoint / "assets", data_config.asset_id)
    horizon, s = config.model.action_horizon, execute_horizon
    if s + max(delays) + s > horizon:
        raise SystemExit(f"execute_horizon {s} and delay {max(delays)} play past a {horizon}-step chunk")
    repack = [
        dataclasses.replace(
            t,
            seed=seed,
            state_dropout=0.0,
            tasks={},
            pick_when_holding=0.0,
            pick_tail_s=0.0,
            prompt_mix=DEPLOYED,
            box_dropout={},
            box_timing="sticky",
            overlap_s=(0.0, 0.0),
        )
        if isinstance(t, rena_policy.AutolabelPrompt)
        else t
        for t in data_config.repack_transforms.inputs
    ]
    norm = data_config.use_quantile_norm
    inputs = _transforms.compose(
        [
            *repack,
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=norm),
            *data_config.model_transforms.inputs,
        ]
    )
    outputs = _transforms.compose(
        [
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(norm_stats, use_quantiles=norm),
            *data_config.data_transforms.outputs,
        ]
    )
    if data_config.action_lookback != 1:
        raise SystemExit(f"{config_name} is not anchored on the last command: a splice here needs its own anchor")
    dataset = _data_loader.create_torch_dataset(data_config, horizon, config.model)

    found = []
    for i in np.linspace(0, len(dataset) - 1 - s, 2 * pairs).round().astype(int):
        a, b = dict(dataset[int(i)]), dict(dataset[int(i) + s])
        if int(a["episode_index"]) == int(b["episode_index"]) and int(b["frame_index"]) == int(a["frame_index"]) + s:
            found.append((a, b))
        if len(found) == pairs:
            break
    found = found[: len(found) - len(found) % batch_size]
    print(f"{len(found)} pairs of held-out frames {s} steps apart")

    model = _policy_config.load_bf16(config, checkpoint / "params")
    plain = nnx_utils.module_jit(model.sample_actions)
    realtime = nnx_utils.module_jit(model.sample_actions_realtime_and_stage)

    def batched(xs):
        return jax.tree.map(lambda *x: np.stack(x), *xs)

    def absolute(xs, actions):
        return np.stack(
            [outputs({"state": x["state"], "actions": a})["actions"] for x, a in zip(xs, actions, strict=True)]
        )

    variants = ["plain", *(f"rtc d_hat={d}" for d in assumed_delays)]
    got = {v: [] for v in ["keep A", *variants]}
    chunk_a, want = [], []
    rng = jax.random.key(seed)
    for start in range(0, len(found), batch_size):
        batch = found[start : start + batch_size]
        rng, k0, k1, n0, n1 = jax.random.split(rng, 5)
        noise_shape = (len(batch), horizon, config.model.action_dim)
        xs0 = [inputs(a) for a, _ in batch]
        a_model = np.asarray(
            plain(k0, _model.Observation.from_dict(batched(xs0)), noise=jax.random.normal(n0, noise_shape))
        )
        a_abs = absolute(xs0, a_model)

        xs1 = []
        for (_, b), a in zip(batch, a_abs, strict=True):
            commanded = np.array(b["action"], dtype=np.float32)
            want.append(commanded[1:].copy())
            # the arm's last command at t1 is A's, and the rest of A, held at its last step, is the chunk to follow
            commanded[0] = a[s - 1]
            commanded[1:] = np.concatenate([a[s:], np.repeat(a[-1:], s, axis=0)])
            xs1.append(inputs(b | {"action": commanded}))
        batch1 = batched(xs1)
        obs1, previous = _model.Observation.from_dict(batch1), jnp.asarray(batch1["actions"])
        noise1 = jax.random.normal(n1, noise_shape)
        chunk_a.append(a_abs)
        got["keep A"].append(np.concatenate([a_abs[:, s:], np.repeat(a_abs[:, -1:], s, axis=1)], axis=1))
        got["plain"].append(absolute(xs1, np.asarray(plain(k1, obs1, noise=noise1))))
        for d_hat in assumed_delays:
            b_model, _ = realtime(
                k1,
                obs1,
                previous,
                jnp.int32(d_hat),
                jnp.int32(horizon - s),
                max_guidance_weight=max_guidance_weight,
                noise=noise1,
            )
            got[f"rtc d_hat={d_hat}"].append(absolute(xs1, np.asarray(b_model)))
        print(f"{start + len(batch)}/{len(found)}", flush=True)

    a_abs, want = np.concatenate(chunk_a), np.stack(want)
    got = {v: np.concatenate(g) for v, g in got.items()}
    step = float(np.abs(np.diff(want[..., :6], axis=1)).mean())
    res = {
        "config": config_name,
        "checkpoint": str(checkpoint),
        "pairs": len(want),
        "execute_horizon": s,
        "max_guidance_weight": max_guidance_weight,
        "recorded_step_rad": step,
        "by_variant": {
            v: {
                d: {
                    "jump_rad": float(np.abs(b[:, d, :6] - a_abs[:, s + d, :6]).mean()),
                    "jump_max_joint_p95_rad": float(
                        np.percentile(np.abs(b[:, d, :6] - a_abs[:, s + d, :6]).max(1), 95)
                    ),
                    "gripper_jump": float(np.abs(b[:, d, 6] - a_abs[:, s + d, 6]).mean()),
                    "played_joint_mae": float(np.abs(b[:, d : d + s, :6] - want[:, d : d + s, :6]).mean()),
                    "played_gripper_mae": float(np.abs(b[:, d : d + s, 6] - want[:, d : d + s, 6]).mean()),
                }
                for d in delays
            }
            for v, b in got.items()
        },
    }
    out.write_text(json.dumps(res, indent=1))
    print(f"recorded commands move {1000 * step:.1f} mrad a step; per actual delay d, jump / played joint MAE (mrad)")
    print(f"{'':16s}" + "".join(f"{f'd={d}':>14s}" for d in delays))
    for v, by_d in res["by_variant"].items():
        cells = "".join(f"{1000 * m['jump_rad']:6.1f} /{1000 * m['played_joint_mae']:6.1f}" for m in by_d.values())
        print(f"{v:16s}{cells}")


if __name__ == "__main__":
    tyro.cli(main)
