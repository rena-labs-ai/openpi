import json
import os
import time
import types
from typing import ClassVar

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


def test_a_model_set_entry_asking_for_boxes_is_also_served_with_gemini_boxing_its_target(monkeypatch, tmp_path):
    config = types.SimpleNamespace(
        name="pi05_ours",
        data=training_config.LeRobotRenaDataConfig(),
        model=types.SimpleNamespace(fake_obs=lambda: None),
    )
    locates, got, warmed = [], [], []

    def gemini_locate(boxes_dir):
        locates.append(boxes_dir)
        return lambda images, command, what: {"image_0": [0.1, 0.1, 0.2, 0.2], "image_1": None, "image_2": None}

    class _Policy:
        def __init__(self, ckpt):
            self.ckpt = ckpt

        def warm(self, obs):
            warmed.append(self.ckpt)

        def infer(self, obs):
            got.append((obs["prompt"], obs.get("target_boxes")))
            return {"actions": np.zeros((2, 7), np.float32)}

    monkeypatch.setattr(training_config, "get_config", {"pi05_ours": config}.__getitem__)
    monkeypatch.setattr(policy_config, "create_trained_policy", lambda _, ckpt, **kwargs: _Policy(ckpt))
    monkeypatch.setattr(serve_policy, "checkpoint_norm_stats", lambda ckpt_dir: None)
    monkeypatch.setattr(serve_policy, "gemini_locate", gemini_locate)
    roster = tmp_path / "models.json"
    roster.write_text(
        json.dumps(
            {
                "default": "ours/2+boxes",
                "models": [
                    {"id": "ours/1", "dir": "/nvme/ours/1", "label": "ours", "boxes": True},
                    {"id": "ours/2", "dir": "/nvme/ours/2", "boxes": True},
                ],
            }
        )
    )
    args = serve_policy.Args(policy=serve_policy.ModelSet(config="pi05_ours", roster=str(roster)))
    policies, default, catalog = serve_policy.create_model_set(args)
    assert sorted(policies) == ["ours/1", "ours/1+boxes", "ours/2", "ours/2+boxes"]
    assert default == "ours/2+boxes"
    assert warmed == ["/nvme/ours/1", "/nvme/ours/2"]
    assert len(locates) == 1
    assert catalog["ours/1+boxes"]["label"] == "ours+boxes"
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in ("image_0", "image_1", "image_2")}
    robot = policies["ours/1+boxes"].for_connection("10.0.0.2")
    robot.infer(robot.prepare({**images, "observation.state": np.zeros(7, np.float32), "prompt": "pick lego"}))
    assert got == [("pick lego", {"image_0": [0.1, 0.1, 0.2, 0.2]})]


def test_boxes_for_a_model_whose_config_draws_none_are_refused(monkeypatch, tmp_path):
    config = types.SimpleNamespace(name="pi05_prod", data=types.SimpleNamespace())
    monkeypatch.setattr(training_config, "get_config", {"pi05_prod": config}.__getitem__)
    monkeypatch.setattr(policy_config, "create_trained_policy", lambda *args, **kwargs: None)
    monkeypatch.setattr(serve_policy, "checkpoint_norm_stats", lambda ckpt_dir: None)
    roster = tmp_path / "models.json"
    roster.write_text(json.dumps({"default": "prod/1", "models": [{"id": "prod/1", "dir": "/x", "boxes": True}]}))
    args = serve_policy.Args(policy=serve_policy.ModelSet(config="pi05_prod", roster=str(roster)))
    with pytest.raises(ValueError, match="pi05_prod draws no boxes"):
        serve_policy.create_model_set(args)


@pytest.mark.parametrize("record", [False, True])
def test_a_single_rena_checkpoint_gets_its_last_command_by_the_clock(monkeypatch, tmp_path, record):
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
    clock = [100.0]
    monkeypatch.setattr(serve_policy.rena_policy.time, "monotonic", lambda: clock[0])
    monkeypatch.chdir(tmp_path)
    args = serve_policy.Args(policy=serve_policy.Checkpoint(config="pi05_ours", dir="/nvme/ours/1"), record=record)
    robot = serve_policy.create_policy(args).for_connection("10.0.0.2")
    state = np.zeros(7, np.float32)
    state[1] = serve_policy.rena_policy.J2_HELD_MAX - 0.5
    robot.infer({"observation.state": state, "prompt": "pick lego"})
    clock[0] += 0.5
    robot.infer({"observation.state": state, "prompt": "pick lego"})
    last_command = state + 0.2
    last_command[1] = state[1]
    np.testing.assert_allclose(sent[1], last_command)


LEGO = [0.45, 0.6, 0.55, 0.75]
SPECK = [0.5, 0.5, 0.51, 0.51]


def _fake_gemini(monkeypatch, reply):
    asked = []

    class _Gemini:
        last_usage: ClassVar[dict] = {"tokens": 1}

        def __init__(self, model):
            pass

        def ask(self, parts, prompt, schema, **kwargs):
            asked.append((parts, prompt, schema))
            return reply

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(serve_policy.pointing, "Gemini", _Gemini)
    return asked


def _images(value=0):
    return {cam: np.full((4, 4, 3), value, np.uint8) for cam in ("image_0", "image_1", "image_2")}


def test_box_variants_without_a_gemini_key_fail_at_startup(monkeypatch, tmp_path):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        serve_policy.gemini_locate(tmp_path)


def test_gemini_answers_by_camera_name_so_each_box_lands_on_its_own_camera_and_specks_are_dropped(
    monkeypatch, tmp_path
):
    def view(box):
        y0, x0, y1, x1 = (round(v * 1000) for v in (box[1], box[0], box[3], box[2]))
        return {"visible": True, "point": [(y0 + y1) // 2, (x0 + x1) // 2], "box_2d": [y0, x0, y1, x1]}

    asked = _fake_gemini(
        monkeypatch,
        {
            "left_base_camera": view(LEGO),
            "right_base_camera": {"visible": False, "point": [], "box_2d": []},
            "wrist_camera": view(SPECK),
        },
    )
    found = serve_policy.gemini_locate(tmp_path)(_images(), "pick up the lego", "the lego")
    assert found == {"image_0": None, "image_2": pytest.approx(LEGO), "image_1": None}
    ((parts, prompt, schema),) = asked
    assert parts[0::2] == ["Image 1: right base camera", "Image 2: left base camera", "Image 3: wrist camera"]
    assert "under its camera's name" in prompt
    assert sorted(schema["required"]) == ["left_base_camera", "right_base_camera", "wrist_camera"]


def test_a_gemini_box_with_its_corners_swapped_is_put_in_order(monkeypatch, tmp_path):
    y0, x0, y1, x1 = (round(v * 1000) for v in (LEGO[1], LEGO[0], LEGO[3], LEGO[2]))
    swapped = {"visible": True, "point": [(y0 + y1) // 2, (x0 + x1) // 2], "box_2d": [y1, x1, y0, x0]}
    _fake_gemini(monkeypatch, {"left_base_camera": swapped})
    found = serve_policy.gemini_locate(tmp_path)(_images(), "pick up the lego", "the lego")
    assert found["image_2"] == pytest.approx(LEGO)


def test_each_gemini_call_keeps_the_frames_it_saw_beside_its_whole_answer(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch, {})
    locate = serve_policy.gemini_locate(tmp_path)
    for value in (1, 2):
        locate(_images(value), "pick up the lego", "the lego")
    records = sorted(tmp_path.glob("*.json"))
    assert len(records) == 2
    for value, path in zip((1, 2), records, strict=True):
        record = json.loads(path.read_text())
        assert record["answer"] == {"image_0": None, "image_2": None, "image_1": None}
        frames = np.load(tmp_path / record["frames"])
        assert sorted(frames.files) == ["image_0", "image_1", "image_2"]
        assert (frames["image_1"] == value).all()


def test_a_target_with_a_slash_is_saved_under_a_safe_file_name(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch, {})
    serve_policy.gemini_locate(tmp_path)(_images(), "pick up the red/blue cup", "the red/blue cup")
    assert [p.suffix for p in sorted(tmp_path.iterdir())] == [".jpg", ".json", ".npz"]


def test_a_long_target_is_saved_under_a_name_the_file_system_takes(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch, {})
    what = "the " + "very " * 100 + "small red lego brick"
    serve_policy.gemini_locate(tmp_path)(_images(), f"pick up {what}", what)
    assert len(list(tmp_path.iterdir())) == 3
    assert max(len(p.name) for p in tmp_path.iterdir()) < 100


def test_gemini_answers_older_than_the_kept_days_are_deleted_at_startup(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch, {})
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text("{}")
    new.write_text("{}")
    expired = time.time() - (serve_policy.BOXES_KEPT_DAYS + 1) * 86400
    os.utime(old, (expired, expired))
    serve_policy.gemini_locate(tmp_path)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.json"]


def test_the_frames_are_kept_even_when_gemini_fails(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch, {})
    monkeypatch.setattr(serve_policy, "ask_frames_by_camera", lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        serve_policy.gemini_locate(tmp_path)(_images(), "pick up the lego", "the lego")
    assert [p.suffix for p in tmp_path.iterdir()] == [".npz"]


@pytest.mark.parametrize("asset_id", ["renav2_guarded_v6", "rena/rena_autolabel_v4_interp"])
def test_a_checkpoints_norm_stats_load_from_its_one_asset_id_even_a_nested_one(tmp_path, asset_id):
    stats = {"state": normalize.NormStats(mean=np.array([1.0, 2.0]), std=np.array([3.0, 4.0]))}
    normalize.save(tmp_path / "assets" / asset_id, stats)
    (tmp_path / "params").mkdir()
    assert serve_policy.checkpoint_norm_stats(str(tmp_path))["state"].mean.tolist() == [1.0, 2.0]
