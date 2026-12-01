import json
import sys
import types

import numpy as np

from . import serve_policy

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


def test_a_sim_lego_keeps_its_base_box_that_a_robot_would_drop(monkeypatch, tmp_path):
    _fake_gemini(monkeypatch)
    images = {cam: np.zeros((4, 4, 3), np.uint8) for cam in ("image_0", "image_1", "image_2")}
    robot = serve_policy.gemini_locate(tmp_path / "robot")(images, "pick up the lego", "the lego")
    sim = serve_policy.gemini_locate(tmp_path / "sim", min_box_area=serve_policy.SIM_MIN_BOX_AREA)(
        images, "pick up the lego", "the lego"
    )
    assert robot == {"image_0": None, "image_2": None, "image_1": None}
    assert sim == {"image_0": LEGO, "image_2": None, "image_1": None}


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
