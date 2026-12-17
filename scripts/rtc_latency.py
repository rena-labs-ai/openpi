"""How long a chunk takes with real-time chunking's guidance, against the plain chunk the server samples now, on this
machine's accelerator.

The model is a config's, built as the server builds it (load_bf16: weights in bfloat16, moved to the accelerator
whole), with random weights: the compute is the same whatever they are. "prefix + 1 step" is the image and prompt pass
with a single denoising step, close to what a reading of the stage head alone would cost.

    uv run scripts/rtc_latency.py --config pi05_rena_cotrain_grounding_mv_picktail
"""

import dataclasses
import time

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import tyro

from openpi.shared import nnx_utils
from openpi.training import config as _config


@dataclasses.dataclass
class Args:
    config: str = "pi05_rena_cotrain_grounding_mv_picktail"
    runs: int = 50
    # in steps of the chunk; 8 covers the robot's p95 latency at 25 fps, 10 is its 0.4 s stage-reading period
    inference_delay: int = 8
    execute_horizon: int = 10


def timed_ms(call, runs: int) -> np.ndarray:
    jax.block_until_ready(call())
    out = []
    for _ in range(runs):
        start = time.perf_counter()
        jax.block_until_ready(call())
        out.append(time.perf_counter() - start)
    return 1000 * np.asarray(out)


def main(args: Args) -> None:
    model_config = _config.get_config(args.config).model
    with jax.default_device(jax.devices("cpu")[0]):
        model = model_config.create(jax.random.key(0))
    graphdef, state = nnx.split(model)
    state = jax.tree.map(lambda x: x.astype(jnp.bfloat16) if jnp.issubdtype(x.dtype, jnp.floating) else x, state)
    model = nnx.merge(graphdef, jax.device_put(state, jax.devices()[0]))

    obs = model_config.fake_obs()
    horizon = model_config.action_horizon
    previous = jnp.zeros((1, horizon, model_config.action_dim))
    delay, attention_end = jnp.int32(args.inference_delay), jnp.int32(horizon - args.execute_horizon)
    plain = nnx_utils.module_jit(model.sample_actions_and_stage)
    realtime = nnx_utils.module_jit(model.sample_actions_realtime_and_stage)
    rng = jax.random.key(1)

    print(f"{jax.devices()[0].device_kind}, {args.config}: {horizon}-step chunks, {model_config.max_token_len} tokens")
    for name, call in (
        ("plain chunk", lambda: plain(rng, obs)),
        ("realtime chunk", lambda: realtime(rng, obs, previous, delay, attention_end)),
        ("prefix + 1 step", lambda: plain(rng, obs, num_steps=1)),
    ):
        ms = timed_ms(call, args.runs)
        print(
            f"{name:16s} p50 {np.percentile(ms, 50):6.1f} ms  p95 {np.percentile(ms, 95):6.1f}  max {ms.max():6.1f}"
            f"  ({args.runs} runs)"
        )


if __name__ == "__main__":
    main(tyro.cli(Args))
