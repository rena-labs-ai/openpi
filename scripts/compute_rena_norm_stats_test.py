import types

import numpy as np
import pandas as pd

from . import compute_rena_norm_stats


def test_chunks_repeat_the_episodes_edges_as_lerobot_pads_them():
    action = np.arange(4)[:, None] * np.ones((1, 7))
    got = compute_rena_norm_stats.chunks(action, action, horizon=3, lookback=1)
    np.testing.assert_array_equal(got[..., 0], [[0, 0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 3], [2, 3, 3, 3]])


def test_stats_give_each_step_its_own_row_with_the_joints_relative_to_the_last_command(tmp_path):
    files = []
    for i, n in enumerate((5, 6)):
        state = np.arange(n * 7, dtype=np.float32).reshape(n, 7) / 100
        files.append(tmp_path / f"episode_{i:06d}.parquet")
        # each episode holds one command: its joints never move from it, whatever the measured state
        action = np.full((n, 7), i + 1, np.float32)
        pd.DataFrame({"observation.state": list(state), "action": list(action)}).to_parquet(files[-1])

    config = types.SimpleNamespace(model=types.SimpleNamespace(action_horizon=3))
    norm = compute_rena_norm_stats.compute(config, types.SimpleNamespace(action_lookback=1), files)
    assert norm["actions"].mean.shape == (3, 7)
    assert norm["state"].mean.shape == (7,)
    np.testing.assert_allclose(norm["actions"].mean[:, :6], 0.0, atol=1e-6)
    np.testing.assert_allclose(norm["actions"].mean[:, 6], (5 * 1 + 6 * 2) / 11, atol=1e-6)
