import json
import os
import sys
import types

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np
import pytest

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


LEGO = [0.506, 0.697, 0.541, 0.752]  # a simulated brick in a base camera: 0.19% of it
SPECK = [0.5, 0.5, 0.51, 0.51]


def _fake_gemini(monkeypatch):
    answer = {
        "image_0": {"point": [0.52, 0.72], "box": LEGO},
        "image_2": None,
        "image_1": {"point": [0, 0], "box": SPECK},
    }
    pointing = types.SimpleNamespace(ask_frames=lambda frames, command, what, thinking: (answer, {"tokens": 1}))
    look = types.SimpleNamespace(sheet=lambda images, answer: np.zeros((2, 2, 3), np.uint8))
    monkeypatch.setitem(sys.modules, "pointing", pointing)
    monkeypatch.setitem(sys.modules, "look", look)
    return answer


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
