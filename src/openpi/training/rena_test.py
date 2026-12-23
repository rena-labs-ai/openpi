import dataclasses
import json

from autolabel_prompts import Mix
import jax
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
import pytest

from openpi import transforms as _transforms
import openpi.models.pi0_config as _pi0_config
from openpi.policies import rena_policy
from openpi.shared import normalize as _normalize
from openpi.training import config as _config
from openpi.training import data_loader as _data_loader
from openpi.training.misc import rena_config

MASK = _transforms.make_bool_mask(6, -1)


def test_command_anchor_makes_joint_actions_relative_to_the_last_command_and_back():
    state = np.array([0.0, -1.0, 1.0, 0.5, 0.0, 0.0, 0.3], np.float32)
    prev = np.array([0.1, -0.9, 1.1, 0.6, 0.1, 0.1, 0.9], np.float32)
    chunk = np.stack([prev, prev + 0.2, prev + 0.4]).astype(np.float32)
    data = rena_policy.AnchorOnCommand()(rena_policy.SplitPrevAction()({"observation.state": state, "actions": chunk}))
    np.testing.assert_allclose(data["observation.state"], [0.1, -0.9, 1.1, 0.6, 0.1, 0.1, 0.3])
    rel = _transforms.DeltaActions(MASK)({"state": data["observation.state"], "actions": np.array(data["actions"])})
    np.testing.assert_allclose(rel["actions"][:, :6], [[0.2] * 6, [0.4] * 6], atol=1e-6)
    np.testing.assert_allclose(rel["actions"][:, 6], [1.1, 1.3], atol=1e-6)
    back = _transforms.AbsoluteActions(MASK)(rel)
    np.testing.assert_allclose(back["actions"], chunk[1:], atol=1e-6)


def test_per_timestep_stats_map_each_steps_quantiles_to_minus_one_and_one_and_round_trip():
    q01 = np.stack([np.full(7, -0.1 * (k + 1)) for k in range(3)])
    q99 = -q01
    stats = {"actions": _normalize.NormStats(mean=np.zeros((3, 7)), std=np.ones((3, 7)), q01=q01, q99=q99)}
    normed = _transforms.Normalize(stats, use_quantiles=True)({"actions": q99.copy()})["actions"]
    np.testing.assert_allclose(normed, np.ones((3, 7)), atol=1e-4)
    padded = np.concatenate([normed, np.full((3, 25), 7.0)], axis=-1)
    back = _transforms.Unnormalize(stats, use_quantiles=True)({"actions": padded})["actions"]
    np.testing.assert_allclose(back[:, :7], q99, atol=1e-4)
    np.testing.assert_allclose(back[:, 7:], 7.0)


def test_rena_split_holds_out_about_one_in_twenty_recordings_by_source_key(tmp_path):
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(
        "\n".join(
            json.dumps({"episode_index": i, "source_key": f"robot/task/ep_{i}", "dataset": "lab/a"})
            for i in range(2000)
        )
    )
    split = _config.rena_split(labels)
    assert split["train"].isdisjoint(split["holdout"])
    assert split["train"] | split["holdout"] == set(range(2000))
    assert 60 <= len(split["holdout"]) <= 140
    labels.write_text(
        "\n".join(
            json.dumps({"episode_index": 5000 + i, "source_key": f"robot/task/ep_{i}", "dataset": "lab/a"})
            for i in range(2000)
        )
    )
    assert {i - 5000 for i in _config.rena_split(labels)["holdout"]} == split["holdout"]


def test_a_record_with_a_finding_not_allowed_is_in_neither_split(tmp_path):
    labels = tmp_path / "autolabel.jsonl"
    keys = ["robot/a:52", "robot/a:71", "robot/a:0", "robot/a:1"]  # the first two hash into the holdout
    findings = [[], [{"kind": "no_target"}], [], [{"kind": "no_target"}]]
    labels.write_text(
        "\n".join(
            json.dumps({"episode_index": i, "source_key": k, "findings": f})
            for i, (k, f) in enumerate(zip(keys, findings, strict=True))
        )
    )
    assert _config.rena_split(labels) == {"train": {2}, "holdout": {0}}
    assert _config.rena_split(labels, ("no_target",)) == {"train": {2, 3}, "holdout": {0, 1}}


def test_an_excluded_recording_is_in_neither_split(tmp_path):
    labels = tmp_path / "autolabel.jsonl"
    held_out, trained = ["robot/a:52", "robot/a:71"], ["robot/a:0", "robot/a:1"]
    labels.write_text(
        "\n".join(json.dumps({"episode_index": i, "source_key": k}) for i, k in enumerate(held_out + trained))
    )
    data = _config.LeRobotRenaDataConfig(exclude_source_keys=(held_out[1], trained[1]))
    assert data.split(labels) == {"train": {2}, "holdout": {0}}


def test_a_masked_out_grounded_image_changes_no_flow_loss():
    config = _pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32")
    model = config.create(jax.random.key(0))
    obs, act = config.fake_obs(2), config.fake_act(2)
    masked = dataclasses.replace(obs, image_masks={**obs.image_masks, "grounded_rgb": np.zeros(2, bool)})
    other = dataclasses.replace(
        masked, images={**masked.images, "grounded_rgb": np.ones_like(masked.images["grounded_rgb"])}
    )
    np.testing.assert_array_equal(
        model.compute_loss(jax.random.key(1), masked, act), model.compute_loss(jax.random.key(1), other, act)
    )


def _lerobot_repo(home, repo_id, episodes, labels=None, frames=4):
    cams = [f"observation.images.{cam}" for cam in rena_policy.CAMERAS.values()]
    vec = {"dtype": "float32", "shape": (7,), "names": None}
    features = {
        "observation.state": vec,
        "action": vec,
        "observation.task_stage": {"dtype": "int64", "shape": (1,), "names": None},
        **{cam: {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channel"]} for cam in cams},
    }
    dataset = LeRobotDataset.create(repo_id, fps=10, root=home / repo_id, features=features, use_videos=False)
    for _ in range(episodes):
        for _ in range(frames):
            dataset.add_frame(
                {
                    "observation.state": np.zeros(7, np.float32),
                    "action": np.zeros(7, np.float32),
                    "observation.task_stage": np.zeros(1, np.int64),
                    **{cam: np.zeros((8, 8, 3), np.uint8) for cam in cams},
                    "task": "pick cube",
                }
            )
        dataset.save_episode()
    if labels is not None:
        (home / repo_id / "meta/autolabel.jsonl").write_text("\n".join(json.dumps(rec) for rec in labels))


def _picks(episode, source_key, obj, *findings):
    return {
        "episode_index": episode,
        "source_key": source_key,
        "instruction": f"pick {obj}",
        "fps": 10,
        "skills": [{"name": "pick", "start": 0, "object": obj}],
        "findings": [{"kind": kind} for kind in findings],
    }


def _ch_samples(home, *repo_ids, allow_findings=()):
    model = _pi0_config.Pi0Config(pi05=True)
    factory = _config.LeRobotRenaDataConfig(
        repo_ids=repo_ids,
        base_config=_config.DataConfig(prompt_from_task=True),
        prompt_mix=Mix(task=1.0, skill=0.0, boxes=0.0),
        allow_findings=allow_findings,
    )
    data_config = factory.create(home / "assets", model)
    dataset = _data_loader.create_torch_dataset(data_config, 3, model)
    repack = _transforms.compose(data_config.repack_transforms.inputs)
    return [(int(dataset[i]["episode_index"]), repack(dataset[i])["prompt"]) for i in range(len(dataset))]


def test_a_ch_repo_trains_only_its_episodes_with_a_label(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    _lerobot_repo(tmp_path, "deployment/r1_ch", 4, [_picks(0, "robot/a:1", "red cube")])
    assert _ch_samples(tmp_path, "deployment/r1_ch") == [(0, "pick red cube")] * 4


def test_a_ch_repo_trains_a_recording_with_findings_only_when_the_config_allows_each_kind(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    labels = [
        _picks(0, "robot/a:1", "red cube"),
        _picks(1, "robot/a:2", "blue ball", "no_target"),
        _picks(2, "robot/b:1", "green cup", "no_target", "argus_outcome"),
    ]
    _lerobot_repo(tmp_path, "deployment/r1_ch", 3, labels)
    assert {e for e, _ in _ch_samples(tmp_path, "deployment/r1_ch")} == {0}
    assert {e for e, _ in _ch_samples(tmp_path, "deployment/r1_ch", allow_findings=("no_target",))} == {0, 1}
    with pytest.raises(ValueError, match="no_skills"):
        _ch_samples(tmp_path, "deployment/r1_ch", allow_findings=("no_skills",))


def test_a_repo_without_labels_is_left_out_and_a_list_with_none_labelled_or_one_absent_is_refused(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    _lerobot_repo(tmp_path, "lab/a_ch", 1, [_picks(0, "robot/a:1", "red cube")])
    _lerobot_repo(tmp_path, "lab/b_ch", 1)
    _lerobot_repo(tmp_path, "lab/c_ch", 1)
    assert _ch_samples(tmp_path, "lab/a_ch", "lab/b_ch") == [(0, "pick red cube")] * 4
    with pytest.raises(ValueError, match=r"none of \['lab/b_ch', 'lab/c_ch'\] has a labelled train episode"):
        _ch_samples(tmp_path, "lab/b_ch", "lab/c_ch")
    with pytest.raises(ValueError, match=rf"\['lab/d_ch'\] are not under HF_LEROBOT_HOME \({tmp_path}\)"):
        _ch_samples(tmp_path, "lab/a_ch", "lab/d_ch")


def test_swap_and_detect_refuse_a_repo_without_its_inventory(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    _lerobot_repo(tmp_path, "lab/a_ch", 1, [_picks(0, "robot/a:1", "red cube")])
    model = _pi0_config.Pi0Config(pi05=True, language_targets=True)

    def create(tasks):
        return _config.LeRobotRenaDataConfig(repo_ids=("lab/a_ch",), tasks=tasks).create(tmp_path / "assets", model)

    create({"overlay": 0.1})
    with pytest.raises(ValueError, match=r"\['lab/a_ch'\] have no meta/inventory.jsonl.*must write it"):
        create({"swap": 0.1})


def test_ch_repos_that_share_an_episode_index_keep_their_own_labels(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    _lerobot_repo(tmp_path, "lab/a_ch", 1, [_picks(0, "robot/a:1", "red cube")])
    _lerobot_repo(tmp_path, "lab/b_ch", 2, [_picks(1, "robot/b:2", "green cup"), _picks(0, "robot/b:1", "blue ball")])
    assert _ch_samples(tmp_path, "lab/a_ch", "lab/b_ch") == [
        *[(0, "pick red cube")] * 4,
        *[(0, "pick blue ball")] * 4,
        *[(1, "pick green cup")] * 4,
    ]


def _pick_cut():
    box = [{"box": [0.25, 0.25, 0.5, 0.5]}]
    pick = {cam: {"frames": [0, 10, 20], "labels": box * 3} for cam in rena_policy.CAMERAS.values()}
    place = {cam: {"frames": [30], "labels": box} for cam in rena_policy.CAMERAS.values()}
    skill = {"object": "red cube", "ref_frame": 0}
    return {
        "episode_index": 0,
        "source_episode_index": 7,
        "source_key": "robot/a:1",
        "instruction": "pick red cube and place in bowl",
        "fps": 10,
        "n_frames": 40,
        "image_sizes": {cam: [8, 8] for cam in rena_policy.CAMERAS.values()},
        "skills": [
            skill
            | {"name": "pick", "start": 0, "end": 20, "done": 20, "goal": {"frame": 20}, "track": pick, "deploy": pick},
            skill
            | {
                "name": "place",
                "container": "bowl",
                "start": 24,
                "end": 39,
                "done": 39,
                "goal": {"frame": 39},
                "track": place,
                "deploy": place,
            },
        ],
        "findings": [],
        "cut": {"src_start_frame": 100, "src_end_frame": 139, "kind": "pick"},
    }


def test_the_ch_config_prompts_every_frame_of_a_pick_cut_whose_place_is_clipped(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    _lerobot_repo(tmp_path, "deployment/r1_ch", 1, [_pick_cut()], frames=40)
    (tmp_path / "deployment/r1_ch/meta" / rena_config.GROUNDING_INVENTORY).write_text("")
    config = _cli(monkeypatch, "pi05_rena_grounding_ch", "--data.repo-ids", "deployment/r1_ch")
    data_config = config.data.create(tmp_path / "assets", config.model)
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    samples = [dataset[i] for i in range(len(dataset))]
    first_words = set()
    for seed in range(20):
        repack = _transforms.compose(
            [
                rena_policy.RepoPrompts({r: dataclasses.replace(p, seed=seed) for r, p in t.prompts.items()})
                if isinstance(t, rena_policy.RepoPrompts)
                else t
                for t in data_config.repack_transforms.inputs
            ]
        )
        first_words |= {repack(sample)["prompt"].split()[0] for sample in samples}
    assert {"pick", "place"} <= first_words


def _cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["train.py", *argv, "--exp-name=x"])
    return _config.cli()


def test_the_rena_configs_take_their_repos_from_the_command_line(monkeypatch):
    config = _cli(monkeypatch, "pi05_rena_grounding_ch_lora", "--data.repo-ids", "deployment/r1_ch", "lab/a_ch")
    assert tuple(config.data.repo_ids) == ("deployment/r1_ch", "lab/a_ch")
    v6 = _cli(monkeypatch, "pi05_rena_cotrain_grounding_mv_picktail_v6_lora")
    assert tuple(v6.data.repo_ids) == ("rena/rena_autolabel_v6_interp",)


def test_the_rena_configs_build_without_their_repos_as_a_serving_host_does(tmp_path, monkeypatch):
    monkeypatch.setattr("lerobot.common.constants.HF_LEROBOT_HOME", tmp_path)
    configs = {c.name: c for c in rena_config.get_rena_configs()}
    for name, asset_id in (
        ("pi05_rena_cotrain_grounding_mv_picktail_v6", "rena/rena_autolabel_v6_interp"),
        ("pi05_rena_grounding_ch", "rena_ch"),
    ):
        data_config = configs[name].data.create(tmp_path, configs[name].model)
        assert (data_config.repo_id, data_config.repo_episodes, data_config.asset_id) == (None, {}, asset_id)
        with pytest.raises(ValueError, match=f"--data.repo-ids lists that are under HF_LEROBOT_HOME \\({tmp_path}\\)"):
            _data_loader.create_torch_dataset(data_config, 3, configs[name].model)


def test_a_rena_config_refuses_episodes_on_its_base_config(tmp_path):
    factory = _config.LeRobotRenaDataConfig(repo_ids=("lab/a_ch",), base_config=_config.DataConfig(episodes=[0]))
    with pytest.raises(ValueError, match="selects episodes per repo"):
        factory.create(tmp_path, _pi0_config.Pi0Config(pi05=True))
