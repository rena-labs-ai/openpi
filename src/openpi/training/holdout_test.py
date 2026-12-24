import json

import numpy as np

import openpi.models.pi0_config as _pi0_config
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training import holdout
from openpi.training import rena_test


def chunk(gripper_switch_at: int | None, joints: float = 0.0) -> np.ndarray:
    c = np.zeros((50, 7))
    c[..., :6] = joints
    if gripper_switch_at is not None:
        c[gripper_switch_at:, 6] = 1.0
    return c


def test_a_gripper_switch_counts_as_caught_within_five_steps_of_the_commanded_one():
    want = np.stack([chunk(10), chunk(10), chunk(None), chunk(None)])
    got = np.stack([chunk(15), chunk(16), chunk(None), chunk(30)])
    s = holdout.summary(got, want)
    assert s["gripper_events"] == 2
    assert s["gripper_event_recall"] == 0.5
    assert s["gripper_false_switch"] == 0.5
    assert s["gripper_mae"] == (5 + 6 + 20) / (4 * 50)


def test_joint_errors_cover_the_whole_chunk_per_step_and_per_joint():
    want = np.stack([chunk(None)])
    got = np.stack([chunk(None, joints=0.1)])
    got[0, 49, :6] = 1.1
    got[0, :, 5] += 0.5
    s = holdout.summary(got, want)
    np.testing.assert_allclose(s["joint_mae_by_step"][0], 0.1 + 0.5 / 6, atol=1e-4)
    np.testing.assert_allclose(s["joint_mae_by_step"][49], 1.1 + 0.5 / 6, atol=1e-4)
    np.testing.assert_allclose(s["joint_mae_per_joint"], [0.12] * 5 + [0.62])
    np.testing.assert_allclose(s["joint_mae"], 0.12 + 0.5 / 6)


def _labelled_repos(home, monkeypatch, repos):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", home)
    labels = {}
    for repo, source in repos.items():
        labels[repo] = home / repo / "meta/autolabel.jsonl"
        labels[repo].parent.mkdir(parents=True)
        labels[repo].write_text(
            "\n".join(json.dumps({"episode_index": i, "source_key": f"{source}/ep_{i}"}) for i in range(200))
        )
    config = _config.TrainConfig(
        name="test",
        model=_pi0_config.Pi0Config(pi05=True),
        data=_config.LeRobotRenaDataConfig(
            repo_ids=tuple(repos), base_config=_config.DataConfig(prompt_from_task=True)
        ),
    )
    loaded = {}
    monkeypatch.setattr(
        _data_loader, "create_torch_dataset", lambda data_config, *_: loaded.update(data_config.repo_episodes) or []
    )
    assert holdout.load(config, {}, batch_size=2) is None
    return labels, loaded


def test_load_takes_the_frames_of_rena_splits_held_out_episodes(tmp_path, monkeypatch):
    labels, loaded = _labelled_repos(tmp_path, monkeypatch, {"rena/test": "robot"})
    assert loaded == {"rena/test": sorted(_config.rena_split(labels["rena/test"])["holdout"])}
    assert 0 < len(loaded["rena/test"]) < 30


def test_a_two_repo_holdout_takes_only_each_repos_own_held_out_episodes(tmp_path, monkeypatch):
    labels, loaded = _labelled_repos(tmp_path, monkeypatch, {"lab/a_ch": "robot_a", "deployment/r1_ch": "robot_b"})
    splits = {repo: _config.rena_split(path) for repo, path in labels.items()}
    assert loaded == {repo: sorted(split["holdout"]) for repo, split in splits.items()}
    assert loaded["lab/a_ch"] != loaded["deployment/r1_ch"]
    assert all(set(loaded[repo]).isdisjoint(split["train"]) for repo, split in splits.items())


def test_each_scored_frame_takes_the_dataset_of_its_own_repos_record(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    # robot/a:52 and :71 hash into the holdout, :0 and :1 into train
    repos = [("lab/a_ch", "lab/a", "robot/a:52", "robot/a:0"), ("deployment/r1_ch", "r1", "robot/a:71", "robot/a:1")]
    for repo, dataset, *source_keys in repos:
        records = [
            {
                "episode_index": episode,
                "source_key": source_key,
                "dataset": dataset,
                "instruction": "pick red cube",
                "fps": 10,
                "skills": [{"name": "pick", "start": 0, "object": "red cube", "track": {}, "deploy": {}}],
            }
            for episode, source_key in enumerate(source_keys)
        ]
        rena_test._lerobot_repo(tmp_path, repo, 2, records)  # noqa: SLF001
    config = _config.TrainConfig(
        name="test",
        model=_pi0_config.Pi0Config(pi05=True),
        data=_config.LeRobotRenaDataConfig(
            repo_ids=("lab/a_ch", "deployment/r1_ch"), base_config=_config.DataConfig(prompt_from_task=True)
        ),
    )
    assert holdout.load(config, {}, batch_size=1).datasets == ["lab/a"] * 4 + ["r1"] * 4
