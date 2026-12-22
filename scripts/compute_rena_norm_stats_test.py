import types

import numpy as np
import pandas as pd

from . import compute_rena_norm_stats


def test_chunks_repeat_the_episodes_edges_as_lerobot_pads_them():
    action = np.arange(4)[:, None] * np.ones((1, 7))
    got = compute_rena_norm_stats.chunks(action, action, horizon=3, lookback=1)
    np.testing.assert_array_equal(got[..., 0], [[0, 0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 3], [2, 3, 3, 3]])


def test_per_timestep_stats_give_each_step_of_the_chunk_its_own_row(tmp_path):
    files = []
    for i, n in enumerate((5, 6)):
        state = np.arange(n * 7, dtype=np.float32).reshape(n, 7) / 100 + i
        files.append(tmp_path / f"episode_{i:06d}.parquet")
        pd.DataFrame({"observation.state": list(state), "action": list(state + 0.5)}).to_parquet(files[-1])

    def stats(action_norm, anchor):
        config = types.SimpleNamespace(
            model=types.SimpleNamespace(action_horizon=3),
            data=types.SimpleNamespace(anchor=anchor, action_norm=action_norm),
        )
        data_config = types.SimpleNamespace(action_lookback=1 if anchor == "command" else 0)
        return compute_rena_norm_stats.compute(config, data_config, files)

    per_step = stats("per_timestep", "state")
    assert per_step["actions"].mean.shape == (3, 7)
    assert per_step["state"].mean.shape == (7,)
    # the first step's joints are 0.5 past the state on every frame; the gripper stays absolute
    np.testing.assert_allclose(per_step["actions"].mean[0, :6], 0.5, atol=1e-6)
    np.testing.assert_allclose(per_step["actions"].std[0, :6], 0.0, atol=1e-6)
    assert per_step["actions"].mean[0, 6] > 0.5
    assert stats("global", "command")["actions"].mean.shape == (7,)
