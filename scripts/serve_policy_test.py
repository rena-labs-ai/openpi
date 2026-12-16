import json
import os
import types

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

from openpi.policies import policy_config
from openpi.shared import normalize
from openpi.training import config as training_config

from . import serve_policy


def test_catalog_fields_carry_the_roster_entry_without_its_dir():
    grammar = {"version": "f104d8817c18", "objects": ["lego"]}
    entry = {
        "id": "a/1",
        "label": "a",
        "delivered_at": "2026-09-25T03:00:00+00:00",
        "task_grammar": grammar,
        "dir": "/nvme/a/1",
    }
    assert serve_policy.catalog_fields(entry) == {
        "label": "a",
        "delivered_at": "2026-09-25T03:00:00+00:00",
        "task_grammar": grammar,
    }


def test_a_field_the_roster_lacks_is_null_and_the_label_falls_back_to_the_id():
    assert serve_policy.catalog_fields({"id": "a/1", "dir": "/nvme/a/1"}) == {
        "label": "a/1",
        "delivered_at": None,
        "task_grammar": None,
    }


def test_a_model_set_entry_builds_from_its_own_config_and_a_command_anchored_one_gets_a_command_anchor(
    monkeypatch, tmp_path
):
    def config(name, data):
        return types.SimpleNamespace(name=name, data=data, model=types.SimpleNamespace(fake_obs=lambda: name))

    configs = {
        "pi05_prod": config("pi05_prod", types.SimpleNamespace()),
        "pi05_ours": config("pi05_ours", training_config.LeRobotRenaDataConfig()),
    }
    built, warmed = {}, []

    class _Policy:
        def warm(self, obs):
            warmed.append(obs)

    def create(train_config, ckpt_dir, **kwargs):
        built[ckpt_dir] = train_config.name
        return _Policy()

    monkeypatch.setattr(training_config, "get_config", configs.__getitem__)
    monkeypatch.setattr(policy_config, "create_trained_policy", create)
    monkeypatch.setattr(serve_policy, "checkpoint_norm_stats", lambda ckpt_dir: None)
    roster = tmp_path / "models.json"
    roster.write_text(
        json.dumps(
            {
                "default": "ours/1",
                "models": [
                    {"id": "prod/1", "dir": "/nvme/prod/1"},
                    {"id": "prod/2", "dir": "/nvme/prod/2"},
                    {"id": "ours/1", "dir": "/nvme/ours/1", "config": "pi05_ours", "label": "ours"},
                ],
            }
        )
    )
    args = serve_policy.Args(policy=serve_policy.ModelSet(config="pi05_prod", roster=str(roster)))
    policies, default, catalog = serve_policy.create_model_set(args)
    assert built == {"/nvme/prod/1": "pi05_prod", "/nvme/prod/2": "pi05_prod", "/nvme/ours/1": "pi05_ours"}
    assert isinstance(policies["prod/1"], _Policy)
    assert isinstance(policies["ours/1"], serve_policy.rena_policy.CommandAnchor)
    assert default == "ours/1"
    assert warmed == ["pi05_prod", "pi05_ours"]
    assert catalog["ours/1"] == {"label": "ours", "delivered_at": None, "task_grammar": None}


def _named_boxes(monkeypatch):
    config = types.SimpleNamespace(
        name="pi05_ours",
        data=training_config.LeRobotRenaDataConfig(),
        model=types.SimpleNamespace(fake_obs=lambda: None),
    )
    calls = types.SimpleNamespace(locates=[], got=[], warmed=[])

    def gemini_locate(boxes_dir, *, min_box_area, named):
        calls.locates.append(named)
        return lambda images, command, what: ({"image_0": [0.1, 0.1, 0.2, 0.2]}, "red lego brick")

    class _Policy:
        def __init__(self, ckpt):
            self.ckpt = ckpt

        def warm(self, obs):
            calls.warmed.append(self.ckpt)

        def infer(self, obs):
            calls.got.append((obs["prompt"], obs.get("target_boxes", {}).get("image_0")))
            return {"actions": np.zeros((2, 7), np.float32)}

    monkeypatch.setattr(training_config, "get_config", {"pi05_ours": config}.__getitem__)
    monkeypatch.setattr(policy_config, "create_trained_policy", lambda _, ckpt, **kwargs: _Policy(ckpt))
    monkeypatch.setattr(serve_policy, "checkpoint_norm_stats", lambda ckpt_dir: None)
    monkeypatch.setattr(serve_policy, "gemini_locate", gemini_locate)
    return calls


def _pick_lego(policy):
    images = {
        f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in serve_policy.rena_policy.CAMERAS.values()
    }
    policy.for_connection("10.0.0.2").infer(
        {**images, "observation.state": np.zeros(7, np.float32), "prompt": "pick lego"}
    )


def test_a_model_set_entry_asking_for_named_boxes_is_also_served_with_gemini_naming_and_boxing_its_target(
    monkeypatch, tmp_path
):
    calls = _named_boxes(monkeypatch)
    roster = tmp_path / "models.json"
    roster.write_text(
        json.dumps(
            {
                "default": "ours/2+box_names",
                "models": [
                    {"id": "ours/1", "dir": "/nvme/ours/1", "label": "ours", "box_names": True},
                    {"id": "ours/2", "dir": "/nvme/ours/2", "box_names": True},
                ],
            }
        )
    )
    args = serve_policy.Args(policy=serve_policy.ModelSet(config="pi05_ours", roster=str(roster)))
    policies, default, catalog = serve_policy.create_model_set(args)
    assert sorted(policies) == ["ours/1", "ours/1+box_names", "ours/2", "ours/2+box_names"]
    assert default == "ours/2+box_names"
    assert calls.warmed == ["/nvme/ours/1", "/nvme/ours/2"]
    assert calls.locates == [True]
    assert catalog["ours/1+box_names"]["label"] == "ours+box_names"
    _pick_lego(policies["ours/1+box_names"])
    assert calls.got == [("pick red lego brick", [0.1, 0.1, 0.2, 0.2])]


def test_a_roster_entry_asking_for_named_boxes_is_served_and_recorded_under_its_own_id(monkeypatch, tmp_path):
    calls = _named_boxes(monkeypatch)
    entry = {"id": "ours/1", "config": "pi05_ours", "dir": "/nvme/ours/1", "box_names": True}
    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps({"default": "ours/1+box_names", "models": [entry]}))
    records = tmp_path / "records"
    policies, default = serve_policy.create_roster(serve_policy.Roster(path=str(roster), record_dir=str(records)))
    assert sorted(policies) == ["ours/1", "ours/1+box_names"]
    assert default == "ours/1+box_names"
    _pick_lego(policies["ours/1+box_names"])
    assert calls.got[-1] == ("pick red lego brick", [0.1, 0.1, 0.2, 0.2])
    assert (records / "ours" / "1+box_names").is_dir()

    roster.write_text(json.dumps({"default": "ours/1", "models": [{**entry, "tracked_box_names": True}]}))
    with pytest.raises(ValueError, match="ours/1 asks for tracked_box_names, but there is no tracker address"):
        serve_policy.create_roster(serve_policy.Roster(path=str(roster)))


@pytest.mark.parametrize("record", [False, True])
@pytest.mark.parametrize("sim", [False, True])
def test_a_single_command_anchored_checkpoint_gets_its_last_command_by_the_arm_in_sim_and_by_the_clock_on_a_robot(
    monkeypatch, tmp_path, sim, record
):
    config = types.SimpleNamespace(name="pi05_ours", data=training_config.LeRobotRenaDataConfig())
    sent = []

    class _Policy:
        def infer(self, obs):
            sent.append(np.asarray(obs["observation.prev_action"]).copy())
            end = np.asarray(obs["observation.state"], np.float32) + 0.2
            end[1] = obs["observation.state"][1]
            return {"actions": np.stack([end, end])}

    monkeypatch.setattr(training_config, "get_config", {"pi05_ours": config}.__getitem__)
    monkeypatch.setattr(policy_config, "create_trained_policy", lambda *args, **kwargs: _Policy())
    monkeypatch.setattr(serve_policy.rena_policy.time, "monotonic", lambda: 100.0)
    monkeypatch.chdir(tmp_path)
    args = serve_policy.Args(
        policy=serve_policy.Checkpoint(config="pi05_ours", dir="/nvme/ours/1", sim=sim), record=record
    )
    robot = serve_policy.create_policy(args).for_connection("10.0.0.2")
    state = np.zeros(7, np.float32)
    state[1] = serve_policy.rena_policy.J2_HELD_MAX - 0.5
    for _ in range(2):
        robot.infer({"observation.state": state, "prompt": "pick lego"})
    last_command = state + 0.2
    last_command[1] = state[1]
    np.testing.assert_allclose(sent[1], last_command if sim else state)


LEGO = [0.506, 0.697, 0.541, 0.752]  # a simulated brick in a base camera: 0.19% of it
SPECK = [0.5, 0.5, 0.51, 0.51]


def _fake_gemini(monkeypatch):
    answer = {
        "image_0": {"point": [0.52, 0.72], "box": LEGO},
        "image_2": None,
        "image_1": {"point": [0, 0], "box": SPECK},
    }
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(
        serve_policy.pointing, "ask_frames", lambda frames, command, what, thinking: (answer, {"tokens": 1})
    )
    return answer


def test_box_variants_without_a_gemini_key_fail_at_startup(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        serve_policy.gemini_locate(tmp_path)


def test_a_sim_lego_keeps_its_base_box_that_a_robot_would_drop_grown_to_the_robots_smallest(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch)
    images = {cam: np.zeros((4, 4, 3), np.uint8) for cam in ("image_0", "image_1", "image_2")}
    robot = serve_policy.gemini_locate(tmp_path / "robot")(images, "pick up the lego", "the lego")
    sim = serve_policy.gemini_locate(tmp_path / "sim", min_box_area=serve_policy.SIM_MIN_BOX_AREA)(
        images, "pick up the lego", "the lego"
    )
    assert robot == {"image_0": None, "image_2": None, "image_1": None}
    assert sim["image_2"] is None
    assert sim["image_1"] is None
    grown = sim["image_0"]
    assert serve_policy.box_area(grown) == pytest.approx(serve_policy.MIN_BOX_AREA)
    assert (grown[0] + grown[2]) / 2 == pytest.approx((LEGO[0] + LEGO[2]) / 2)
    assert (grown[1] + grown[3]) / 2 == pytest.approx((LEGO[1] + LEGO[3]) / 2)
    assert (grown[2] - grown[0]) / (grown[3] - grown[1]) == pytest.approx((LEGO[2] - LEGO[0]) / (LEGO[3] - LEGO[1]))


def test_a_grown_box_stops_at_the_image_edge_and_a_big_box_stays_as_it_is():
    assert serve_policy.grow_box([0.0, 0.0, 0.02, 0.02]) == pytest.approx([0.0, 0.0, 0.03236, 0.03236], abs=1e-5)
    assert serve_policy.grow_box([0.1, 0.1, 0.2, 0.3]) == [0.1, 0.1, 0.2, 0.3]


def test_each_gemini_call_keeps_the_frames_it_saw_beside_its_whole_answer(monkeypatch, tmp_path):
    answer = _fake_gemini(monkeypatch)
    locate = serve_policy.gemini_locate(tmp_path)
    for value in (1, 2):  # two calls within the same second
        images = {cam: np.full((4, 4, 3), value, np.uint8) for cam in ("image_0", "image_1", "image_2")}
        locate(images, "pick up the lego", "the lego")
    records = sorted(tmp_path.glob("*.json"))
    assert len(records) == 2
    for value, path in zip((1, 2), records, strict=True):
        record = json.loads(path.read_text())
        assert record["answer"] == answer
        frames = np.load(tmp_path / record["frames"])
        assert sorted(frames.files) == ["image_0", "image_1", "image_2"]
        assert (frames["image_1"] == value).all()


def test_a_target_with_a_slash_is_saved_under_a_safe_file_name(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch)
    locate = serve_policy.gemini_locate(tmp_path)
    images = {cam: np.zeros((4, 4, 3), np.uint8) for cam in ("image_0", "image_1", "image_2")}
    locate(images, "pick up the red/blue cup", "the red/blue cup")
    assert [p.suffix for p in sorted(tmp_path.iterdir())] == [".jpg", ".json", ".npz"]


@pytest.mark.parametrize("asset_id", ["renav2_guarded_v6", "rena/rena_autolabel_v4_interp"])
def test_a_checkpoints_norm_stats_load_from_its_one_asset_id_even_a_nested_one(tmp_path, asset_id):
    stats = {"state": normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([3.0, 4.0]))}
    normalize.save(tmp_path / "assets" / asset_id, stats)
    (tmp_path / "params").mkdir()
    assert serve_policy.checkpoint_norm_stats(str(tmp_path))["state"].mean.tolist() == [1.0, 2.0]


def test_box_variants_of_a_model_whose_config_draws_no_boxes_are_refused():
    variants = serve_policy.box_variants("boxes", None, sim=False)
    config = types.SimpleNamespace(name="pi05_prod", data=types.SimpleNamespace())
    with pytest.raises(ValueError, match="pi05_prod draws no boxes"):
        variants({"id": "prod/1", "boxes": True}, lambda vid: None, config)
