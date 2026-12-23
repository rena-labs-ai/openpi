import json
import types

import numpy as np
import pandas as pd

import openpi.models.pi0_config as _pi0_config
from openpi.training import config as _config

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


def test_a_config_of_several_repos_takes_stats_over_each_repos_labelled_episodes(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    monkeypatch.setenv("OPENPI_DATA_HOME", str(tmp_path / "cache"))
    for repo, source_key in (("lab/a_ch", "robot/a:1"), ("lab/b_ch", "robot/b:1")):
        for i, n in enumerate((5, 6)):
            path = tmp_path / repo / f"data/chunk-000/episode_{i:06d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            zeros = list(np.zeros((n, 7), np.float32))
            pd.DataFrame({"observation.state": zeros, "action": zeros}).to_parquet(path)
        (tmp_path / repo / "meta").mkdir()
        (tmp_path / repo / "meta/autolabel.jsonl").write_text(
            json.dumps({"episode_index": 1, "source_key": source_key, "findings": []})
        )
    config = _config.TrainConfig(
        name="ch",
        model=_pi0_config.Pi0Config(pi05=True, action_horizon=3),
        data=_config.LeRobotRenaDataConfig(
            repo_ids=("lab/a_ch", "lab/b_ch"), assets=_config.AssetsConfig(asset_id="x")
        ),
        assets_base_dir=str(tmp_path / "assets"),
    )
    compute_rena_norm_stats.main(config)
    assert "2 episodes, 12 frames" in capsys.readouterr().out
    covered = tmp_path / "assets/ch/x" / compute_rena_norm_stats.COVERED
    assert json.loads(covered.read_text()) == {"lab/a_ch": [1], "lab/b_ch": [1]}
