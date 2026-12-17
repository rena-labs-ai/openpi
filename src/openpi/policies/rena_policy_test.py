import threading

import numpy as np

from openpi import transforms
from openpi.policies import rena_policy


def test_target_box_is_outlined_in_magenta_on_its_camera_only():
    grey = np.full((480, 640, 3), 128, np.uint8)
    out = rena_policy.RenaInputs()(
        {
            **{f"observation.images.{cam}": grey for cam in ("image_0", "image_1", "image_2")},
            "observation.state": np.zeros(7),
            "target_boxes": {"image_0": [0.25, 0.25, 0.75, 0.75]},
        }
    )
    base = out["image"]["base_0_rgb"]
    assert base[120, 320].tolist() == [255, 0, 255]
    assert base[240, 160].tolist() == [255, 0, 255]
    assert base[240, 320].tolist() == [128, 128, 128]
    assert base[100, 320].tolist() == [128, 128, 128]
    assert (out["image"]["left_wrist_0_rgb"] == 128).all()
    assert "target_boxes" not in out


def test_client_request_fills_the_three_camera_slots_and_masks_out_the_grounded_one():
    out = rena_policy.RenaInputs()(
        {
            "observation.images.image_0": np.zeros((480, 640, 3), np.uint8),
            "observation.images.image_1": np.zeros((480, 640, 3), np.uint8),
            "observation.images.image_2": np.zeros((640, 480, 3), np.uint8),
            "observation.state": np.zeros(7, np.float32),
            "prompt": "pick toy fruit",
        }
    )
    assert {slot: im.shape for slot, im in out["image"].items()} == {
        "base_0_rgb": (480, 640, 3),
        "left_wrist_0_rgb": (480, 640, 3),
        "right_wrist_0_rgb": (640, 480, 3),
        "grounded_rgb": (480, 640, 3),
    }
    assert not out["image"]["grounded_rgb"].any()
    assert {slot: bool(m) for slot, m in out["image_mask"].items()} == {
        "base_0_rgb": True,
        "left_wrist_0_rgb": True,
        "right_wrist_0_rgb": True,
        "grounded_rgb": False,
    }
    assert out["state"].tolist() == [0.0] * 7
    assert out["prompt"] == "pick toy fruit"


def test_outputs_give_the_stage_probabilities_and_their_argmax():
    out = rena_policy.RenaOutputs()({"actions": np.ones((50, 32)), "stage_logits": np.log([0.1, 0.7, 0.2])})
    assert out["actions"].shape == (50, 7)
    assert out["task_stage"] == 1
    np.testing.assert_allclose(out["stage_probs"], [0.1, 0.7, 0.2], rtol=1e-6)


class _Echo:
    """A policy that answers with a 2-step chunk ending at the request's state + 0.2, and records prev_action."""

    def __init__(self):
        self.prev = []

    def infer(self, obs):
        self.prev.append(np.asarray(obs["observation.prev_action"]).copy())
        end = np.asarray(obs["observation.state"], np.float32) + 0.2
        end[1] = -1.0  # inside the work zone, so the held joint_2 cap leaves it
        return {"actions": np.stack([end, end])}


def test_stage_readings_while_a_chunk_plays_leave_the_next_chunk_anchored_on_the_played_one(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(rena_policy.time, "monotonic", lambda: clock[0])
    echo = _Echo()
    anchor = rena_policy.CommandAnchor(echo, fps=1.0)  # a 2-step chunk plays for 2 s
    state = np.zeros(7, np.float32)
    state[1] = -1.0
    anchor.infer({"observation.state": state, "prompt": "pick lego"})
    for t in (100.4, 100.8, 101.2, 101.6):
        clock[0] = t
        anchor.infer({"observation.state": state + 0.05, "prompt": "pick lego", "stage_only": True})
    clock[0] = 102.1
    anchor.infer({"observation.state": state + 0.1, "prompt": "pick lego"})
    np.testing.assert_allclose(echo.prev[1], state + 0.05)
    played = state + 0.2
    played[1] = -1.0
    np.testing.assert_allclose(echo.prev[5], played)


def test_each_client_of_one_model_continues_from_its_own_last_command(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(rena_policy.time, "monotonic", lambda: clock[0])
    echo = _Echo()
    anchor = rena_policy.CommandAnchor(echo, fps=1.0)
    a, b = anchor.for_connection("70.48.185.28"), anchor.for_connection("50.21.71.48")
    state_a, state_b = np.zeros(7, np.float32), np.full(7, 0.5, np.float32)
    state_a[1] = state_b[1] = -1.0
    for t, client, state in (
        (100, a, state_a),
        (100, b, state_b),
        (102.5, a, state_a + 0.1),
        (102.5, b, state_b + 0.1),
    ):
        clock[0] = t
        client.infer({"observation.state": state, "prompt": "pick lego"})
    np.testing.assert_allclose(echo.prev[2][[0, 2]], (state_a + 0.2)[[0, 2]])
    np.testing.assert_allclose(echo.prev[3][[0, 2]], (state_b + 0.2)[[0, 2]])


def test_command_anchor_makes_joint_actions_relative_to_the_last_command_and_back():
    mask = transforms.make_bool_mask(6, -1)
    state = np.array([0.0, -1.0, 1.0, 0.5, 0.0, 0.0, 0.3], np.float32)
    prev = np.array([0.1, -0.9, 1.1, 0.6, 0.1, 0.1, 0.9], np.float32)
    chunk = np.stack([prev, prev + 0.2, prev + 0.4]).astype(np.float32)
    data = rena_policy.AnchorOnCommand()(
        {"observation.state": state, "observation.prev_action": prev, "actions": chunk[1:]}
    )
    np.testing.assert_allclose(data["observation.state"], [0.1, -0.9, 1.1, 0.6, 0.1, 0.1, 0.3])
    rel = transforms.DeltaActions(mask)({"state": data["observation.state"], "actions": np.array(data["actions"])})
    np.testing.assert_allclose(rel["actions"][:, :6], [[0.2] * 6, [0.4] * 6], atol=1e-6)
    np.testing.assert_allclose(rel["actions"][:, 6], [1.1, 1.3], atol=1e-6)
    back = transforms.AbsoluteActions(mask)(rel)
    np.testing.assert_allclose(back["actions"], chunk[1:], atol=1e-6)


def _boxes(asked, *, gate=None, entered=None):
    def locate(images, command, what):
        asked.append(command)
        if entered is not None:
            entered.set()
        if gate is not None:
            assert gate.wait(5)
        return {"image_0": [0.1, 0.1, 0.2, 0.2], "image_1": [0.4, 0.4, 0.6, 0.6], "image_2": None}

    return locate


class _Recording:
    def __init__(self):
        self.prompts, self.boxes = [], []

    def for_connection(self, client):
        return self

    def infer(self, obs):
        self.prompts.append(obs["prompt"])
        self.boxes.append(obs.get("target_boxes"))
        return {"actions": np.zeros((2, 7))}


def _pick(prompt="pick stuffed toys"):
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    return {**images, "observation.state": np.zeros(7, np.float32), "prompt": prompt}


def _ask(policy, obs):
    return policy.infer(policy.prepare(obs))


def test_boxes_are_found_once_per_trial_on_the_base_cameras_and_other_prompts_pass_through():
    asked, policy = [], _Recording()
    boxes = rena_policy.StaticBoxes(policy, _boxes(asked)).for_connection("70.48.185.28")
    for prompt in ("pick lego", "pick lego", "place lego on shelf", "pick up the lego and place it in the bin"):
        _ask(boxes, _pick(prompt))
    assert asked == ["pick up the lego", "place the lego on the shelf"]
    base = {"image_0": [0.1, 0.1, 0.2, 0.2]}
    assert policy.boxes == [base, base, base, None]


def test_a_robot_that_reconnects_with_the_same_prompt_continues_its_trial_without_asking_gemini_again():
    asked, policy = [], _Recording()
    boxes = rena_policy.StaticBoxes(policy, _boxes(asked))
    gave_up = boxes.for_connection("70.48.185.28")
    gave_up.prepare(_pick())
    retry = boxes.for_connection("70.48.185.28")
    _ask(retry, _pick())
    _ask(retry, _pick())
    _ask(boxes.for_connection("50.21.71.48"), _pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]
    assert len(policy.prompts) == 3


def test_a_retry_waits_for_the_gemini_answer_in_flight_instead_of_asking_again():
    asked, gate, entered, policy = [], threading.Event(), threading.Event(), _Recording()
    boxes = rena_policy.StaticBoxes(policy, _boxes(asked, gate=gate, entered=entered))
    first = threading.Thread(target=boxes.for_connection("70.48.185.28").prepare, args=(_pick(),))
    first.start()
    assert entered.wait(5)
    retry = boxes.for_connection("70.48.185.28")
    second = threading.Thread(target=_ask, args=(retry, _pick()))
    second.start()
    gate.set()
    first.join(5)
    second.join(5)
    assert asked == ["pick up the stuffed toys"]
    assert policy.boxes == [{"image_0": [0.1, 0.1, 0.2, 0.2]}]


def test_a_robot_behind_the_same_address_starting_the_same_command_mid_trial_gets_its_own_boxes():
    asked = []
    boxes = rena_policy.StaticBoxes(_Recording(), _boxes(asked))
    running = boxes.for_connection("70.48.185.28")
    _ask(running, _pick())
    _ask(boxes.for_connection("70.48.185.28"), _pick())
    _ask(running, _pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]


def test_a_reconnect_after_the_reuse_window_starts_a_new_trial(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(rena_policy.time, "monotonic", lambda: now[0])
    asked = []
    boxes = rena_policy.StaticBoxes(_Recording(), _boxes(asked))
    boxes.for_connection("70.48.185.28").prepare(_pick())
    now[0] += rena_policy.RECONNECT_S + 1
    _ask(boxes.for_connection("70.48.185.28"), _pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]


def test_a_request_that_skipped_prepare_reaches_the_policy_as_sent():
    asked, policy = [], _Recording()
    rena_policy.StaticBoxes(policy, _boxes(asked)).for_connection("70.48.185.28").infer(_pick())
    assert asked == []
    assert policy.boxes == [None]
