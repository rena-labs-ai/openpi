import collections
import json
import threading

import numpy as np
import pytest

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


def _labels():
    track = {
        "image_0": {"frames": [0, 50], "labels": [{"box": [0.25, 0.25, 0.5, 0.5]}, None]},
        "image_1": {"frames": [0, 50], "labels": [{"box": [0.0, 0.5, 0.5, 1.0]}, {"box": [0.1, 0.1, 0.2, 0.2]}]},
    }
    return {
        "episode_index": 3,
        "source_key": "renav2_pnp_1:1",
        "instruction": "pick plush toy and place in box",
        "fps": 25,
        "image_sizes": {"image_0": [640, 480], "image_1": [640, 480], "image_2": [480, 640]},
        "skills": [
            {"name": "pick", "start": 0, "object": "white plush lamb toy", "track": track, "deploy": track},
            {
                "name": "place",
                "start": 60,
                "object": "white plush lamb toy",
                "container": "cardboard box",
                "track": track,
                "deploy": track,
            },
        ],
        "argus_labels": {
            "timeline": [
                {
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "action": "reach toward",
                    "object": "white plush lamb toy (left)",
                    "destination": None,
                    "spatial_relation": None,
                },
                {
                    "start_s": 2.0,
                    "end_s": 4.0,
                    "action": "lower and release",
                    "object": "white plush lamb toy",
                    "destination": "cardboard box",
                    "spatial_relation": "into the",
                },
            ]
        },
    }


def test_annotation_gives_the_skill_its_tracked_boxes_and_the_argus_phase():
    pytest.importorskip("autolabel_prompts")
    from autolabel_prompts import loc_box

    rec = _labels()
    right, wrist = loc_box([0.25, 0.25, 0.5, 0.5], (640, 480), 224), loc_box([0.0, 0.5, 0.5, 1.0], (640, 480), 224)
    assert rena_policy.annotation(rec, 10, boxes=True) == (
        f"Right: {right} Left:⟦ none⟧ Wrist: {wrist}; pick up the white plush lamb toy; reach toward: white plush lamb toy"
    )
    assert rena_policy.annotation(rec, 30, boxes=False) == "pick up the white plush lamb toy"
    assert rena_policy.annotation(rec, 60, boxes=False) == (
        "place the white plush lamb toy in the cardboard box; lower and release: white plush lamb toy, into the "
        "cardboard box"
    )
    del rec["argus_labels"]
    assert rena_policy.annotation(rec, 10, boxes=False) == "pick up the white plush lamb toy"


def test_annotation_leaves_out_a_skill_the_prompt_already_states():
    pytest.importorskip("autolabel_prompts")
    rec = _labels()
    assert rena_policy.annotation(rec, 10, boxes=False, prompt="pick white plush lamb toy") == (
        "reach toward: white plush lamb toy"
    )
    assert rena_policy.annotation(rec, 30, boxes=False, prompt="pick white plush lamb toy") == ""
    # a prompt naming the object more specifically than the target would also states it
    generic = {"object": "plush toy"}
    assert rena_policy.annotation(rec, 30, boxes=False, names=generic, prompt="pick white plush lamb toy") == ""


@pytest.mark.parametrize(
    "prompt",
    [
        "pick plush toy and place in box",
        "pick white plush lamb toy and place in cardboard box",
        "pick object",
        "pick plush toy",
    ],
)
def test_annotation_keeps_the_skill_the_prompt_leaves_to_infer(prompt):
    # the task (which skill now), a nameless box prompt, or a generic name where argus has a specific one
    pytest.importorskip("autolabel_prompts")
    assert rena_policy.annotation(_labels(), 30, boxes=False, prompt=prompt) == "pick up the white plush lamb toy"


@pytest.mark.parametrize("boxes_in", ["text", "image"])
def test_annotation_has_boxes_only_when_the_prompt_gives_none(tmp_path, boxes_in):
    pytest.importorskip("autolabel_prompts")
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(_labels()) + "\n")
    prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in=boxes_in, annotate=True)
    given = set()
    for _ in range(40):
        out = prompter({"episode_index": 3, "frame_index": 10, "prompt": "task"})
        has_box = "<loc" in out["prompt"] if boxes_in == "text" else bool(out.get("target_boxes"))
        assert has_box != ("<loc" in out["annotation"])
        given.add(has_box)
    assert given == {True, False}


def test_annotation_names_the_object_as_the_instruction_does_about_half_the_time(tmp_path):
    pytest.importorskip("autolabel_prompts")
    rec = _labels() | {"argus": {"matches_given": True, "issues": []}}
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(rec) + "\n")
    prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", annotate=True)
    outs = [prompter({"episode_index": 3, "frame_index": 30, "prompt": "task"}) for _ in range(400)]
    # the skill is left out only where the prompt stated it
    assert {o["prompt"] for o in outs if "pick up" not in o["annotation"]} <= {
        "pick white plush lamb toy",
        "pick plush toy",
    }
    skills = [o["annotation"].split("; ")[-1] for o in outs if "pick up" in o["annotation"]]
    assert set(skills) == {"pick up the plush toy", "pick up the white plush lamb toy"}
    assert 0.25 < skills.count("pick up the plush toy") / len(skills) < 0.75


def test_with_the_state_in_the_prompt_only_frames_whose_prompt_leaves_it_out_keep_their_annotation(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(_labels()) + "\n")

    def outs(**kw):
        prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", annotate=True, seed=0, **kw)
        return [prompter({"episode_index": 3, "frame_index": f, "prompt": "task"}) for f in range(10, 60)]

    plain = outs(state_dropout=0.5)
    gated = outs(state_dropout=0.5, state_in_prompt=True)
    assert [o["prompt"] for o in gated] == [o["prompt"] for o in plain]
    assert all(g["annotation"] == "" for g in gated if not g["drop_state"])
    assert [g["annotation"] for g in gated if g["drop_state"]] == [p["annotation"] for p in plain if p["drop_state"]]
    assert any(g["annotation"] for g in gated)
    assert any(not g["drop_state"] for g in gated)


def _held_labels(tmp_path):
    rec = _labels()
    rec["skills"][0]["done"], rec["skills"][1]["done"] = 60, 100
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(rec) + "\n")
    return labels


BALL_RIGHT, BALL_LEFT = "Right: <loc0588><loc0614><loc0665><loc0716>", "Left: <loc0102><loc0204><loc0204><loc0281>"


def _inventory(labels):
    ball = {
        "name": "red ball",
        "boxes": {"image_0": [0.6, 0.6, 0.7, 0.7], "image_2": [0.1, 0.1, 0.2, 0.2]},
        "absent": ["image_1"],
    }
    moments = [
        {"frame": 0, "graspable": True} | ball,
        {
            "frame": 0,
            "name": "cardboard box",
            "boxes": {"image_0": [0.0, 0.0, 0.2, 0.2], "image_1": [0.0, 0.0, 0.1, 0.1]},
        },
        # the pick target under another name: its box is the target's
        {"frame": 0, "name": "lamb toy", "boxes": {"image_0": [0.25, 0.25, 0.5, 0.5], "image_2": [0.3, 0.3, 0.4, 0.4]}},
        {"frame": 50, "graspable": True} | ball,
        # the pick target under its own name, on cameras its track does not box
        {
            "frame": 100,
            "name": "White Plush Lamb Toy",
            "boxes": {"image_0": [0.5, 0.5, 0.6, 0.6], "image_2": [0.5, 0.5, 0.6, 0.6]},
            "graspable": True,
        },
    ]
    moments[1]["graspable"], moments[2]["graspable"] = False, True
    labels.with_name("inventory.jsonl").write_text(json.dumps({"episode_index": 3, "moments": moments}) + "\n")


def _weigh(labels, weights):
    """The inventory beside the labels with each named moment's category weight; the others weigh 1."""
    path = labels.with_name("inventory.jsonl")
    line = json.loads(path.read_text())
    line["moments"] = [m | {"weight": weights.get(m["name"], 1.0)} for m in line["moments"]]
    path.write_text(json.dumps(line) + "\n")


def _tasked(labels, tasks, frames, seed=0):
    prompter = rena_policy.AutolabelPrompt(
        str(labels), boxes_in="image", annotate=True, state_in_prompt=True, state_dropout=0.0, seed=seed, tasks=tasks
    )
    return {f: prompter({"episode_index": 3, "frame_index": f, "prompt": "task"}) for f in frames}


def test_swap_asks_anywhere_in_the_pick_for_another_graspable_object_near_an_inventory_moment(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    for seed in range(10):
        # at the pick's start, and late in it (frame 53 of a pick done at 60)
        out = _tasked(labels, {"swap": 1.0}, (3, 10, 53), seed)
        for frame in (3, 53):
            assert {
                k: out[frame][k] for k in ("prompt", "annotation", "target_boxes", "language_only", "drop_state")
            } == {
                "prompt": "pick red ball",
                "annotation": f"{BALL_RIGHT} {BALL_LEFT} Wrist: none",
                "target_boxes": {},
                "language_only": True,
                "drop_state": True,
            }
        # not near a moment
        assert not out[10].get("language_only")


def test_swap_never_asks_for_the_episodes_own_object_whatever_camera_sees_it(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    for seed in range(10):
        # frame 100 is near the pick target's moment alone, under the name its skills give it: detect asks for it
        assert not _tasked(labels, {"swap": 1.0}, (100,), seed)[100].get("language_only")
        assert _tasked(labels, {"detect": 1.0}, (100,), seed)[100]["prompt"] == "detect White Plush Lamb Toy"


def test_detect_asks_for_an_object_near_an_inventory_moment_and_targets_its_box_on_each_camera(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    asked = set()
    for seed in range(30):
        out = _tasked(labels, {"detect": 1.0}, (3, 53, 25), seed)
        assert (out[53]["prompt"], out[53]["annotation"], out[53]["target_boxes"]) == (
            "detect red ball",
            f"{BALL_RIGHT} {BALL_LEFT} Wrist: none",
            {},
        )
        assert out[53]["language_only"]
        assert not out[25].get("language_only")
        asked.add(out[3]["prompt"])
    assert asked == {"detect red ball", "detect cardboard box", "detect lamb toy"}


def test_a_moment_further_than_wrist_near_leaves_its_wrist_label_out_of_the_loss_and_drops_a_wrist_only_box(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    asked = set()
    for seed in range(30):
        out = _tasked(labels, {"detect": 1.0}, (6,), seed)[6]
        asked.add(out["prompt"])
        if out["prompt"] == "detect red ball":
            assert out["annotation"] == f"{BALL_RIGHT} {BALL_LEFT} Wrist:⟦ none⟧"
        if out["prompt"] == "detect cardboard box":
            assert out["annotation"] == "Right: <loc0128><loc0000><loc0281><loc0204> Left:⟦ none⟧ Wrist:⟦ none⟧"
    assert asked == {"detect red ball", "detect cardboard box", "detect lamb toy"}
    moments = 0
    for seed in range(60):
        out = _tasked(labels, {"overlay": 1.0}, (6,), seed)[6]
        # the skill target's own track boxes every camera at every frame; a moment's wrist box is not outlined
        if out["annotation"].endswith(("; red ball", "; cardboard box")):
            moments += 1
            assert "image_1" not in out["target_boxes"]
    assert moments


def test_detect_asks_for_a_moment_in_proportion_to_its_weight(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    _weigh(labels, {"red ball": 3.0})
    asked = collections.Counter(_tasked(labels, {"detect": 1.0}, (3,), seed)[3]["prompt"] for seed in range(600))
    # the ball weighs 3 of the frame's 5
    assert asked.keys() == {"detect red ball", "detect cardboard box", "detect lamb toy"}
    assert abs(asked["detect red ball"] / 600 - 0.6) < 0.07


def test_overlay_outlines_the_skill_target_or_a_nearby_moment_and_targets_every_camera_then_the_name(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    targets = set()
    for seed in range(40):
        out = _tasked(labels, {"overlay": 1.0}, (3, 30, 65), seed)
        # the pick target, seen by the wrist alone at frame 30, its deploy copy the same as its track here
        assert {k: out[30][k] for k in ("prompt", "annotation", "target_boxes", "language_only", "drop_state")} == {
            "prompt": "detect the outlined object",
            "annotation": "Right:⟦ none⟧ Left:⟦ none⟧ Wrist: <loc0204><loc0102><loc0281><loc0204>; white plush lamb toy",
            "target_boxes": {"image_1": [0.1, 0.1, 0.2, 0.2]},
            "language_only": True,
            "drop_state": True,
        }
        assert out[65]["annotation"].endswith("; cardboard box")
        assert 1 <= len(out[3]["target_boxes"]) <= 2
        targets.add(out[3]["annotation"])
    assert targets == {
        "Right: <loc0320><loc0256><loc0512><loc0512> Left:⟦ none⟧ Wrist: <loc0512><loc0000><loc0896><loc0512>; "
        "white plush lamb toy",
        f"{BALL_RIGHT} {BALL_LEFT} Wrist: none; red ball",
        "Right: <loc0128><loc0000><loc0281><loc0204> Left:⟦ none⟧ Wrist: <loc0128><loc0000><loc0204><loc0102>; "
        "cardboard box",
        "Right: <loc0320><loc0256><loc0512><loc0512> Left: <loc0307><loc0358><loc0409><loc0435> Wrist:⟦ none⟧; lamb toy",
    }


def test_frames_no_task_fits_keep_the_prompt_they_had_without_tasks(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    frames = range(10, 44, 3)
    assert _tasked(labels, {"swap": 1.0}, frames) == _tasked(labels, {}, frames)
    labels.with_name("inventory.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="inventory.jsonl"):
        _tasked(labels, {"swap": 1.0}, (3,))
    # the skill target alone, without the inventory
    assert _tasked(labels, {"overlay": 1.0}, (30,))[30]["annotation"] == (
        "Right:⟦ none⟧ Left:⟦ none⟧ Wrist: <loc0204><loc0102><loc0281><loc0204>; white plush lamb toy"
    )


def _task_rates(labels, tasks, frame, draws=2000):
    def kind(out):
        if not out.get("language_only"):
            return "none"
        if out["prompt"] == rena_policy.OVERLAY_PROMPT:
            return "overlay"
        return "detect" if out["prompt"].startswith("detect ") else "swap"

    counts = collections.Counter(kind(_tasked(labels, tasks, (frame,), seed)[frame]) for seed in range(draws))
    return {k: round(v / draws, 2) for k, v in sorted(counts.items())}


def test_each_task_is_drawn_with_its_share_as_its_chance_on_the_frames_it_fits(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    tasks = {"overlay": 0.2, "swap": 0.3, "detect": 0.4}
    rates = _task_rates(labels, tasks, 3)
    assert rates.keys() == {"overlay", "swap", "detect", "none"}
    assert all(abs(rates[k] - p) <= 0.04 for k, p in (tasks | {"none": 0.1}).items()), rates
    # near the pick target alone swap does not fit: the others keep their chance
    rates = _task_rates(labels, tasks, 100)
    assert rates.keys() == {"overlay", "detect", "none"}
    assert all(abs(rates[k] - p) <= 0.04 for k, p in {"overlay": 0.2, "detect": 0.4, "none": 0.4}.items()), rates


@pytest.mark.parametrize("task", ["swap", "detect"])
@pytest.mark.parametrize(("weight", "rate"), [(1.0, 0.2), (2.5, 0.5), (10.0, 0.8)])
def test_swap_and_detect_ask_about_a_frame_as_often_as_its_moments_weigh_up_to_the_cap(tmp_path, task, weight, rate):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    _inventory(labels)
    # frame 53 is near the ball's moment at 50 alone; a weight of 10 is capped at 4
    _weigh(labels, {"red ball": weight})
    assert abs(_task_rates(labels, {task: 0.2}, 53)[task] - rate) <= 0.04


def test_tasks_that_cannot_be_built_are_refused():
    with pytest.raises(ValueError, match="unknown tasks"):
        rena_policy.AutolabelPrompt("x", annotate=True, tasks={"identify": 0.1})
    with pytest.raises(ValueError, match="needs boxes_in 'image'"):
        rena_policy.AutolabelPrompt("x", annotate=True, boxes_in="text", tasks={"overlay": 0.1})
    with pytest.raises(ValueError, match="need annotate"):
        rena_policy.AutolabelPrompt("x", boxes_in="image", tasks={"detect": 0.1})


def test_frames_holding_the_object_can_be_prompted_to_pick_and_then_train_only_the_stage(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", annotate=True, pick_when_holding=1.0, seed=0)
    out = {f: prompter({"episode_index": 3, "frame_index": f, "prompt": "task"}) for f in (30, 70, 95, 120)}
    assert not out[30].get("stage_only")
    assert not out[120].get("stage_only")
    for f in (70, 95):
        assert out[f]["stage_only"]
        assert out[f]["prompt"] in {"pick white plush lamb toy", "pick plush toy"}
        assert out[f]["annotation"] == ""

    inputs = rena_policy.RenaInputs()
    example = rena_policy.make_rena_example() | {"actions": np.zeros((4, 7), np.float32)}
    held, asked = inputs(example | {"stage_only": True}), inputs(example | {"language_only": True})
    assert (bool(held["action_loss_mask"]), bool(held["stage_loss_mask"])) == (False, True)
    assert (bool(asked["action_loss_mask"]), bool(asked["stage_loss_mask"])) == (False, False)
    assert (bool(inputs(example)["action_loss_mask"]), bool(inputs(example)["stage_loss_mask"])) == (True, True)


def test_the_pick_tail_prompts_pick_a_second_past_pick_done_and_holds_pick_chunks_there_as_production_cuts_them(
    tmp_path,
):
    pytest.importorskip("autolabel_prompts")
    from autolabel_prompts import Mix

    labels = _held_labels(tmp_path)  # pick done at 60, 25 fps: the tail is frames 60-84
    tail_end = 84

    skills = Mix(task=0.0, skill=1.0, boxes=0.0)

    def drawn(frame, mix=skills):
        outs = []
        for seed in range(40):
            prompter = rena_policy.AutolabelPrompt(
                str(labels),
                boxes_in="image",
                annotate=True,
                prompt_mix=mix,
                pick_tail_s=1.0,
                action_lookback=1,
                seed=seed,
            )
            # each step's value is its frame: the sequence starts a step before the frame
            actions = np.repeat(np.arange(frame - 1, frame + 50, dtype=np.float32)[:, None], 7, axis=1)
            outs.append(prompter({"episode_index": 3, "frame_index": frame, "prompt": "task", "actions": actions}))
        return outs

    def held_from_tail_end(out, frame):
        steps = out["actions"][:, 0]
        expected = np.minimum(np.arange(frame - 1, frame + 50), tail_end)
        return np.array_equal(steps, expected)

    def untouched(out, frame):
        return np.array_equal(out["actions"][:, 0], np.arange(frame - 1, frame + 50))

    for out in drawn(40):
        assert out["prompt"].startswith("pick ")
        assert held_from_tail_end(out, 40)
        assert out["annotation"]

    in_tail = drawn(70)
    picks = [o for o in in_tail if o["prompt"].startswith("pick ")]
    places = [o for o in in_tail if o["prompt"].startswith("place ")]
    assert picks
    assert places
    assert len(picks) + len(places) == len(in_tail)
    assert all(held_from_tail_end(o, 70) for o in picks)
    assert all(o["annotation"] == "" for o in picks)
    assert all(untouched(o, 70) for o in places)
    assert all(o["annotation"] for o in places)

    for out in drawn(100):
        assert out["prompt"].startswith("place ")
        assert untouched(out, 100)

    for out in drawn(40, mix=Mix(task=1.0, skill=0.0, boxes=0.0)):
        assert " and place in " in out["prompt"]
        assert untouched(out, 40)


def test_a_task_prompt_reading_as_a_pick_holds_no_place_frame(tmp_path):
    pytest.importorskip("autolabel_prompts")
    from autolabel_prompts import Mix

    rec = _labels()
    rec["skills"][0]["done"], rec["skills"][1]["done"] = 60, 100
    rec["instruction"] = "pick plush"  # three recordings' instructions read so
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(rec) + "\n")
    prompter = rena_policy.AutolabelPrompt(
        str(labels),
        boxes_in="image",
        prompt_mix=Mix(task=1.0, skill=0.0, boxes=0.0),
        pick_tail_s=1.0,
        action_lookback=1,
        seed=0,
    )
    actions = np.repeat(np.arange(149, 200, dtype=np.float32)[:, None], 7, axis=1)
    outs = [prompter({"episode_index": 3, "frame_index": 150, "prompt": "task", "actions": actions}) for _ in range(20)]
    assert any(o["prompt"] == "pick plush" for o in outs)
    for out in outs:
        np.testing.assert_array_equal(out["actions"], actions)


def test_a_frame_before_the_first_skill_is_not_picking():
    pytest.importorskip("autolabel_prompts")
    rec = _labels()
    rec["skills"][0]["start"] = 5
    assert not rena_policy._picking(rec, 0, "pick plush toy")  # noqa: SLF001
    assert rena_policy._picking(rec, 5, "pick plush toy")  # noqa: SLF001


def test_without_a_pick_tail_the_prompts_and_actions_are_as_before(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)
    actions = np.arange(51 * 7, dtype=np.float32).reshape(51, 7)

    def out(**kwargs):
        prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", annotate=True, seed=1, **kwargs)
        return prompter({"episode_index": 3, "frame_index": 70, "prompt": "task", "actions": actions})

    plain, zero = out(), out(pick_tail_s=0.0, action_lookback=1)
    assert plain["prompt"] == zero["prompt"]
    assert plain["annotation"] == zero["annotation"]
    np.testing.assert_array_equal(zero["actions"], actions)


def test_box_dropout_leaves_cameras_out_of_box_prompts_but_always_keeps_one(tmp_path):
    pytest.importorskip("autolabel_prompts")
    from autolabel_prompts import Mix

    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(_labels()) + "\n")
    right, wrist = [0.25, 0.25, 0.5, 0.5], [0.0, 0.5, 0.5, 1.0]

    def boxes(dropout):
        prompter = rena_policy.AutolabelPrompt(
            str(labels), boxes_in="image", prompt_mix=Mix(task=0.0, skill=0.0, boxes=1.0), box_dropout=dropout
        )
        return [prompter({"episode_index": 3, "frame_index": 10, "prompt": "task"})["target_boxes"] for _ in range(200)]

    assert all(b == {"image_0": right, "image_1": wrist} for b in boxes({}))
    assert all(b == {"image_1": wrist} for b in boxes({"image_0": 1.0}))
    both_dropped = boxes({"image_0": 1.0, "image_1": 1.0})
    assert {json.dumps(b) for b in both_dropped} == {json.dumps({"image_0": right}), json.dumps({"image_1": wrist})}
    some = boxes({"image_0": 0.5})
    assert 0.3 < sum(b == {"image_1": wrist} for b in some) / len(some) < 0.7


def test_a_prompt_mix_sets_the_share_of_each_prompt_kind(tmp_path):
    pytest.importorskip("autolabel_prompts")
    from autolabel_prompts import Mix

    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(_labels()) + "\n")
    prompter = rena_policy.AutolabelPrompt(
        str(labels), boxes_in="image", prompt_mix=Mix(task=1.0, skill=0.0, boxes=0.0)
    )
    prompts = {prompter({"episode_index": 3, "frame_index": 10, "prompt": "task"})["prompt"] for _ in range(50)}
    assert prompts == {"pick plush toy and place in box", "pick white plush lamb toy and place in cardboard box"}


def test_views_writes_every_robots_cameras_in_one_order_whatever_order_it_is_given():
    pytest.importorskip("autolabel_prompts")
    from autolabel_prompts import CAMS
    from autolabel_prompts import loc_box

    size = dict.fromkeys(("a", "b", "c"), (640, 480))
    box = {k: [0.0, 0.0, 0.5, 0.5] for k in size}
    loc = loc_box([0.0, 0.0, 0.5, 0.5], (640, 480), 224)
    given = [("Left wrist", "c"), ("Right wrist", "b"), ("Scene", "a")]
    assert rena_policy.views(box, size, given) == f"Scene: {loc} Right wrist: {loc} Left wrist: {loc}"
    rena = [("Wrist", "c"), ("Left", "b"), ("Right", "a")]
    assert rena_policy.views(box, size, rena) == f"Right: {loc} Left: {loc} Wrist: {loc}"
    assert [name for name, _ in CAMS] == [n for n in rena_policy.VIEW_ORDER if n in dict(CAMS)]


def test_views_writes_none_where_a_camera_misses_the_object_and_leaves_an_unknown_one_out_of_the_loss():
    pytest.importorskip("autolabel_prompts")
    sizes = {"image_0": (640, 480), "image_2": (480, 640)}
    assert rena_policy.views({"image_0": [0.0, 0.0, 0.5, 0.5]}, sizes, absent=["image_2"]) == (
        "Right: <loc0128><loc0000><loc0512><loc0512> Left: none Wrist:⟦ none⟧"
    )
    assert rena_policy.views({}, sizes, absent=["image_2"]) == ""


def test_a_stored_two_arm_target_is_read_back_right_arm_first_and_any_other_as_it_is():
    two = "left gripper reach: mug; right gripper grasp: cup"
    assert rena_policy.arms_in_order(two) == "right gripper grasp: cup; left gripper reach: mug"
    assert rena_policy.arms_in_order("right gripper grasp: cup; left gripper reach: mug") == (
        "right gripper grasp: cup; left gripper reach: mug"
    )
    for other in ["left hand reach: mug", "both grippers lift: box", "<loc0001><loc0002><loc0003><loc0004> cup"]:
        assert rena_policy.arms_in_order(other) == other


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

    boxes = rena_policy.StaticBoxes(_Policy(), locate, "image", new_trial_after_s=0.0, wrist_first=True, sim=True)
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


def test_in_sim_stage_readings_while_a_chunk_plays_do_not_start_a_new_trial():
    asked = []

    def locate(images, command, what):
        asked.append(command)
        return {"image_0": [0.1, 0.1, 0.2, 0.2]}

    class _Policy:
        def infer(self, obs):
            # a stage reading's chunk is planned afresh, so it can end far from the chunk the arm is playing
            end = np.asarray(obs["observation.state"], np.float32) + (1.0 if obs.get("stage_only") else 0.2)
            end[1] = -1.0
            return {"actions": np.stack([end, end])}

    boxes = rena_policy.StaticBoxes(_Policy(), locate, "image", new_trial_after_s=0.0, sim=True)
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    state = np.zeros(7, np.float32)
    state[1] = -1.0
    boxes.infer({**images, "observation.state": state, "prompt": "pick lego"})
    boxes.infer({**images, "observation.state": state + 0.05, "prompt": "pick lego", "stage_only": True})
    boxes.infer({**images, "observation.state": state + 0.1, "prompt": "pick lego"})
    assert asked == ["pick up the lego"]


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
        rena_policy.CommandAnchor(_Policy(), sim=True), locate, "image", new_trial_after_s=0.0, sim=True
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


@pytest.mark.parametrize("boxes_in", ["image", "text"])
def test_a_nameless_box_policy_gets_the_target_by_its_box_alone_while_gemini_gets_its_name(boxes_in):
    asked, prompts = [], []

    def locate(images, command, what):
        asked.append(what)
        return {"image_0": [0.1, 0.1, 0.2, 0.2]}

    class _Policy:
        def infer(self, obs):
            prompts.append(obs["prompt"])
            return {"actions": np.zeros((2, 7))}

    boxes = rena_policy.StaticBoxes(_Policy(), locate, boxes_in, nameless=True)
    images = {f"observation.images.{cam}": np.zeros((4, 4, 3), np.uint8) for cam in rena_policy.CAMERAS.values()}
    for prompt in ("pick lego", "place lego on shelf", "pick up the lego and place it in the bin"):
        boxes.infer({**images, "observation.state": np.zeros(7, np.float32), "prompt": prompt})
    assert asked == ["the lego", "the shelf"]
    assert [p.split(" at ")[0] for p in prompts] == [
        "pick object",
        "place lego in container",
        "pick up the lego and place it in the bin",
    ]
    assert (" at Right: <loc" in prompts[0]) == (boxes_in == "text")


# The pick target at rest, then lifted, and the container, on the right camera; each deploy copy pointed a little off.
AT_REST, LIFTING, LIFTED = [0.1, 0.1, 0.2, 0.2], [0.1, 0.0, 0.2, 0.1], [0.1, 0.0, 0.2, 0.05]
AT_REST_DEPLOY, LIFTING_DEPLOY, LIFTED_DEPLOY = [0.12, 0.1, 0.2, 0.2], [0.12, 0.0, 0.2, 0.1], [0.12, 0.0, 0.2, 0.05]
BIN, BIN_DEPLOY = [0.5, 0.5, 0.9, 0.9], [0.52, 0.5, 0.9, 0.9]
PICK, PLACE = "pick white plush lamb toy", "place white plush lamb toy in cardboard box"


def _tracked_labels(tmp_path):
    """Pick from frame 0 to 60, place from 60 to 120 at 25 fps, each tracked on the right camera."""
    rec = _labels()
    for sk, frames, track, deploy in (
        (rec["skills"][0], [0, 30, 55], [AT_REST, LIFTING, LIFTED], [AT_REST_DEPLOY, LIFTING_DEPLOY, LIFTED_DEPLOY]),
        (rec["skills"][1], [60, 90, 119], [BIN, BIN, [0.5, 0.5, 0.8, 0.8]], [BIN_DEPLOY, BIN_DEPLOY, BIN_DEPLOY]),
    ):
        sk["track"] = {"image_0": {"frames": frames, "labels": [{"box": b} for b in track]}}
        sk["deploy"] = {"image_0": {"frames": frames, "labels": [{"box": b} for b in deploy]}}
    rec["skills"][0]["done"], rec["skills"][1]["done"] = 60, 110
    del rec["argus_labels"]
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text(json.dumps(rec) + "\n")
    return labels


def _drawn(labels, frame, kinds=(0.0, 0.0, 1.0), **kw):
    from autolabel_prompts import Mix

    mix = Mix(task=kinds[0], skill=kinds[1], boxes=kinds[2], nameless=0.0, class_names=0.0)
    outs = []
    for seed in range(60):
        prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", prompt_mix=mix, seed=seed, **kw)
        outs.append(prompter({"episode_index": 3, "frame_index": frame, "prompt": "task", "task_stage": 2}))
    return outs


def _boxes(outs):
    return {json.dumps(o["target_boxes"].get("image_0")) for o in outs}


def test_sticky_box_prompts_keep_the_boxes_seen_when_the_command_was_issued(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _tracked_labels(tmp_path)
    # late in the pick the object is lifted, but a pick command was issued at the pick's start
    assert _boxes(_drawn(labels, 55, box_timing="sticky")) == {json.dumps(AT_REST), json.dumps(AT_REST_DEPLOY)}
    assert _boxes(_drawn(labels, 115, box_timing="sticky")) == {json.dumps(BIN), json.dumps(BIN_DEPLOY)}
    # requeried, the boxes follow the object up to 2 s back
    assert _boxes(_drawn(labels, 55)) == {
        json.dumps(b) for b in (AT_REST, LIFTING, LIFTED, AT_REST_DEPLOY, LIFTING_DEPLOY, LIFTED_DEPLOY)
    }


def test_overlap_frames_either_side_of_pick_done_are_prompted_to_pick_or_place_and_train_actions_and_stage(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _tracked_labels(tmp_path)
    inputs = rena_policy.RenaInputs()
    example = rena_policy.make_rena_example() | {"actions": np.zeros((4, 7), np.float32)}
    boxes_of = {
        PICK: {json.dumps(AT_REST), json.dumps(AT_REST_DEPLOY)},
        PLACE: {json.dumps(BIN), json.dumps(BIN_DEPLOY)},
    }
    # 0.5 s before pick done (frame 60) to 1 s after: frames 48 to 84
    for frame in (48, 59, 60, 84):
        outs = _drawn(labels, frame, box_timing="sticky", overlap_s=(0.5, 1.0))
        assert {o["prompt"] for o in outs} == {PICK, PLACE}
        for o in outs:
            assert _boxes([o]) <= boxes_of[o["prompt"]]
            model_in = inputs(example | o)
            assert (
                int(model_in["task_stage"]),
                bool(model_in["action_loss_mask"]),
                bool(model_in["stage_loss_mask"]),
            ) == (
                2,
                True,
                True,
            )
    for frame in (47, 85):
        outs = _drawn(labels, frame, box_timing="sticky", overlap_s=(0.5, 1.0))
        assert outs == _drawn(labels, frame, box_timing="sticky")


def test_overlap_frames_prompted_with_the_skill_the_scene_is_not_in_have_no_annotation(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _tracked_labels(tmp_path)
    outs = _drawn(labels, 55, kinds=(0.0, 1.0, 0.0), annotate=True, overlap_s=(0.5, 1.0))
    # the pick skill's clean box at the frame, as the skill prompt gives no box
    assert {(o["prompt"], o["annotation"]) for o in outs} == {
        (PICK, "Right: <loc0128><loc0102><loc0166><loc0204> Left:⟦ none⟧ Wrist:⟦ none⟧"),
        (PLACE, ""),
    }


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

    boxes = rena_policy.StaticBoxes(_Policy(), locate, "image", named=True)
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

    boxes = rena_policy.StaticBoxes(_Policy(), locate, "image", wrist_tracker=_Tracker(), named=True)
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
    boxes = rena_policy.StaticBoxes(policy, _named_boxes(asked), "image", wrist_first=True, named=True)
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
    boxes = rena_policy.StaticBoxes(policy, _named_boxes(asked, gate=gate), "image", named=True)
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
    boxes = rena_policy.StaticBoxes(_Recording(), _named_boxes(asked), "image", named=True)
    running = boxes.for_connection("70.48.185.28")
    running.infer(_pick())
    boxes.for_connection("70.48.185.28").infer(_pick())
    running.infer(_pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]


def test_a_reconnect_after_the_reuse_window_starts_a_new_trial(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(rena_policy.time, "monotonic", lambda: now[0])
    asked = []
    boxes = rena_policy.StaticBoxes(_Recording(), _named_boxes(asked), "image", named=True, reconnect_s=30.0)
    boxes.for_connection("70.48.185.28").prepare(_pick())
    now[0] += 31.0
    boxes.for_connection("70.48.185.28").infer(_pick())
    assert asked == ["pick up the stuffed toys", "pick up the stuffed toys"]


def test_a_client_that_sends_its_last_command_is_anchored_on_it():
    echo = _Echo()
    anchor = rena_policy.CommandAnchor(echo)
    state = np.zeros(7, np.float32)
    state[1] = -1.0
    anchor.infer({"observation.state": state, "prompt": "pick lego"})
    commanded = state + 0.07
    anchor.infer({"observation.state": state + 0.05, "prompt": "pick lego", "observation.prev_action": commanded})
    np.testing.assert_allclose(echo.prev[1], commanded)

    into_the_shell = commanded.copy()
    into_the_shell[1] = rena_policy.J2_HELD_MAX + 0.1
    anchor.infer({"observation.state": state, "prompt": "pick lego", "observation.prev_action": into_the_shell})
    assert echo.prev[2][1] == pytest.approx(rena_policy.J2_HELD_MAX)
