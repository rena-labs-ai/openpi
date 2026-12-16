import threading

import numpy as np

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
    out = rena_policy.RenaInputs()(rena_policy.make_rena_example())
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


def test_outputs_give_the_stage_as_rena_serving_does():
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


def test_in_sim_a_chunk_continues_from_the_last_command_until_the_arm_is_reset():
    echo = _Echo()
    anchor = rena_policy.CommandAnchor(echo, sim=True)
    state = np.zeros(7, np.float32)
    state[1] = -1.0
    anchor.infer({"observation.state": state, "prompt": "pick lego"})
    near = state + 0.1  # tracking the last command (state + 0.2) after a slow, late request
    anchor.infer({"observation.state": near, "prompt": "pick lego"})
    reset = state + 1.0  # a new trial's start pose
    anchor.infer({"observation.state": reset, "prompt": "pick lego"})
    anchor.infer({"observation.state": near, "prompt": "pick toy"})
    np.testing.assert_allclose(echo.prev[0], state)
    np.testing.assert_allclose(echo.prev[1][[0, 2]], (state + 0.2)[[0, 2]])
    np.testing.assert_allclose(echo.prev[2], reset)
    np.testing.assert_allclose(echo.prev[3], near)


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


def test_in_sim_boxes_are_found_once_per_trial_however_slow_the_simulator():
    asked, sent = [], []

    def locate(images, command, what):
        asked.append(command)
        return {"image_0": [0.1, 0.1, 0.2, 0.2], "image_1": [0.3, 0.3, 0.4, 0.4]}

    class _Policy:
        def infer(self, obs):
            sent.append(sorted(obs["target_boxes"]))
            end = np.asarray(obs["observation.state"], np.float32) + 0.2
            end[1] = -1.0
            return {"actions": np.stack([end, end])}

    boxes = rena_policy.StaticBoxes(_Policy(), locate, new_trial_after_s=0.0, wrist_first=True, sim=True)
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    state = np.zeros(7, np.float32)
    state[1] = -1.0
    for s, prompt in (
        (state, "pick lego"),
        (state + 0.1, "pick lego"),  # tracking the last command, however long the simulator took
        (state + 1.0, "pick lego"),  # reset for the next trial
        (state + 1.1, "place lego in bin"),
    ):
        boxes.infer({**images, "observation.state": s, "prompt": prompt})
    assert asked == ["pick up the lego", "pick up the lego", "place the lego in the bin"]
    assert sent == [["image_0", "image_1"], ["image_0"], ["image_0", "image_1"], ["image_0", "image_1"]]


def test_in_sim_each_client_of_one_model_continues_from_its_own_last_command():
    echo = _Echo()
    anchor = rena_policy.CommandAnchor(echo, sim=True)
    a, b = anchor.for_connection(), anchor.for_connection()
    state_a, state_b = np.zeros(7, np.float32), np.full(7, 0.5, np.float32)
    state_a[1] = state_b[1] = -1.0
    for client, state in ((a, state_a), (b, state_b), (a, state_a + 0.1), (b, state_b + 0.1)):
        client.infer({"observation.state": state, "prompt": "pick lego"})
    np.testing.assert_allclose(echo.prev[2][[0, 2]], (state_a + 0.2)[[0, 2]])
    np.testing.assert_allclose(echo.prev[3][[0, 2]], (state_b + 0.2)[[0, 2]])


def test_in_sim_clients_of_one_model_each_get_the_boxes_found_on_their_own_frames():
    asked, sent = [], []

    def locate(images, command, what):
        asked.append(command)
        x = float(images["image_0"][0, 0, 0]) / 10
        return {"image_0": [x, 0.1, x + 0.1, 0.2]}

    class _Policy:
        def infer(self, obs):
            sent.append(obs["target_boxes"]["image_0"][0])
            end = np.asarray(obs["observation.state"], np.float32) + 0.2
            end[1] = -1.0
            return {"actions": np.stack([end, end])}

    boxes = rena_policy.StaticBoxes(
        rena_policy.CommandAnchor(_Policy(), sim=True), locate, new_trial_after_s=0.0, sim=True
    )
    a, b = boxes.for_connection(), boxes.for_connection()
    state = np.zeros(7, np.float32)
    state[1] = -1.0

    def request(value, s):
        images = {
            f"observation.images.{cam}": np.full((4, 4, 3), value, np.uint8) for cam in rena_policy.CAMERAS.values()
        }
        return {**images, "observation.state": s, "prompt": "pick lego"}

    for client, value, s in ((a, 1, state), (b, 2, state), (a, 1, state + 0.1), (b, 2, state + 0.1)):
        client.infer(request(value, s))
    assert asked == ["pick up the lego", "pick up the lego"]
    assert sent == [0.1, 0.2, 0.1, 0.2]


def test_a_nameless_box_policy_gets_the_target_by_its_box_alone_while_gemini_gets_its_name():
    asked, prompts = [], []

    def locate(images, command, what):
        asked.append(what)
        return {"image_0": [0.1, 0.1, 0.2, 0.2]}

    class _Policy:
        def infer(self, obs):
            prompts.append(obs["prompt"])
            return {"actions": np.zeros((2, 7))}

    boxes = rena_policy.StaticBoxes(_Policy(), locate, nameless=True)
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    for prompt in ("pick lego", "place lego on shelf", "pick up the lego and place it in the bin"):
        boxes.infer({**images, "observation.state": np.zeros(7, np.float32), "prompt": prompt})
    assert asked == ["the lego", "the shelf"]
    assert prompts == [
        "pick object",
        "place lego in container",
        "pick up the lego and place it in the bin",
    ]


def test_a_box_names_policy_gets_the_target_by_the_name_gemini_gave_what_it_boxed_once_per_trial():
    asked, prompts = [], []

    def locate(images, command, what):
        asked.append(command)
        if "nothing" in what:
            return {}, "empty floor"
        name = "grey elephant plush toy" if command.startswith("pick") else "blue plastic bin"
        return {"image_0": [0.1, 0.1, 0.2, 0.2], "image_2": None}, name

    class _Policy:
        def infer(self, obs):
            prompts.append(obs["prompt"])
            return {"actions": np.zeros((2, 7))}

    boxes = rena_policy.StaticBoxes(_Policy(), locate, named=True)
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    for prompt in ("pick plush toy", "pick plush toy", "place plush toy in bin", "pick nothing"):
        boxes.infer({**images, "observation.state": np.zeros(7, np.float32), "prompt": prompt})
    assert asked == ["pick up the plush toy", "place the plush toy in the bin", "pick up the nothing"]
    assert prompts == [
        "pick grey elephant plush toy",
        "pick grey elephant plush toy",
        "place plush toy in blue plastic bin",
        "pick nothing",
    ]


def test_a_tracked_box_names_policy_names_the_target_and_takes_later_wrist_boxes_from_the_tracker():
    prompts, wrist_boxes, started = [], [], []

    def locate(images, command, what):
        return {"image_0": [0.1, 0.1, 0.2, 0.2], "image_1": [0.4, 0.4, 0.6, 0.6], "image_2": None}, "crushed soda can"

    class _Tracker:
        def start(self, images, boxes):
            started.append(boxes)

        def stop(self):
            pass

        def latest(self):
            return [0.5, 0.5, 0.7, 0.7], 0.3

    class _Policy:
        def infer(self, obs):
            prompts.append(obs["prompt"])
            wrist_boxes.append(obs["target_boxes"].get(rena_policy.WRIST_CAMERA))
            return {"actions": np.zeros((2, 7))}

    boxes = rena_policy.StaticBoxes(_Policy(), locate, wrist_tracker=_Tracker(), named=True)
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    for _ in range(2):
        boxes.infer({**images, "observation.state": np.zeros(7, np.float32), "prompt": "pick trash"})
    assert started == [{"image_0": [0.1, 0.1, 0.2, 0.2], "image_1": [0.4, 0.4, 0.6, 0.6]}]
    assert prompts == ["pick crushed soda can", "pick crushed soda can"]
    assert wrist_boxes == [[0.4, 0.4, 0.6, 0.6], [0.5, 0.5, 0.7, 0.7]]


def _named_boxes(asked, *, gate=None):
    def locate(images, command, what):
        asked.append(command)
        if gate is not None:
            assert gate.wait(5)
        return {"image_0": [0.1, 0.1, 0.2, 0.2], "image_1": [0.4, 0.4, 0.6, 0.6]}, "orange fox plush toy"

    return locate


class _Recording:
    def __init__(self):
        self.prompts, self.wrist = [], []

    def infer(self, obs):
        self.prompts.append(obs["prompt"])
        self.wrist.append(obs["target_boxes"].get(rena_policy.WRIST_CAMERA))
        return {"actions": np.zeros((2, 7))}


def _pick(prompt="pick stuffed toys"):
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    return {**images, "observation.state": np.zeros(7, np.float32), "prompt": prompt}


def test_a_robot_that_reconnects_with_the_same_prompt_continues_its_trial_without_asking_gemini_again():
    asked, policy = [], _Recording()
    boxes = rena_policy.StaticBoxes(policy, _named_boxes(asked), wrist_first=True, named=True)
    gave_up = boxes.for_connection("70.48.185.28")
    gave_up.prepare(_pick())
    retry = boxes.for_connection("70.48.185.28")
    retry.infer(_pick())
    retry.infer(_pick())
    boxes.for_connection("50.21.71.48").infer(_pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]
    assert policy.prompts == ["pick orange fox plush toy"] * 3
    assert policy.wrist == [[0.4, 0.4, 0.6, 0.6], None, [0.4, 0.4, 0.6, 0.6]]


def test_a_retry_waits_for_the_gemini_answer_in_flight_instead_of_asking_again():
    asked, gate, policy = [], threading.Event(), _Recording()
    boxes = rena_policy.StaticBoxes(policy, _named_boxes(asked, gate=gate), named=True)
    first = threading.Thread(target=boxes.for_connection("70.48.185.28").prepare, args=(_pick(),))
    first.start()
    retry = boxes.for_connection("70.48.185.28")
    second = threading.Thread(target=retry.infer, args=(_pick(),))
    second.start()
    gate.set()
    first.join(5)
    second.join(5)
    assert asked == ["pick up the stuffed toys"]
    assert policy.prompts == ["pick orange fox plush toy"]


def test_a_robot_behind_the_same_address_starting_the_same_command_mid_trial_gets_its_own_boxes():
    asked = []
    boxes = rena_policy.StaticBoxes(_Recording(), _named_boxes(asked), named=True)
    running = boxes.for_connection("70.48.185.28")
    running.infer(_pick())
    boxes.for_connection("70.48.185.28").infer(_pick())
    running.infer(_pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]


def test_a_reconnect_after_the_reuse_window_starts_a_new_trial(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(rena_policy.time, "monotonic", lambda: now[0])
    asked = []
    boxes = rena_policy.StaticBoxes(_Recording(), _named_boxes(asked), named=True, reconnect_s=30.0)
    boxes.for_connection("70.48.185.28").prepare(_pick())
    now[0] += 31.0
    boxes.for_connection("70.48.185.28").infer(_pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]
