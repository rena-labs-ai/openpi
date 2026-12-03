import json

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
        f"Right: {right} Wrist: {wrist}; pick up the white plush lamb toy; reach toward: white plush lamb toy"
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


def test_identification_frames_box_the_skill_target_ask_its_name_and_leave_every_other_prompt_as_it_was(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels = _held_labels(tmp_path)

    def outs(identify):
        prompter = rena_policy.AutolabelPrompt(
            str(labels),
            boxes_in="image",
            annotate=True,
            state_in_prompt=True,
            state_dropout=1.0,
            seed=0,
            identify=identify,
        )
        return [prompter({"episode_index": 3, "frame_index": f, "prompt": "task"}) for f in range(0, 90, 3)]

    plain, mixed = outs(0.0), outs(0.5)
    asked = [m for m in mixed if m.get("identify_only")]
    assert asked
    assert len(asked) < len(mixed)
    for m in asked:
        assert m["prompt"] == rena_policy.IDENTIFY_PROMPT
        assert m["target_boxes"]
        assert set(m["target_boxes"]) <= {"image_0", "image_1"}
        assert m["annotation"] in {"white plush lamb toy", "cardboard box", "plush toy", "box"}
    kept = [(p, m) for p, m in zip(plain, mixed, strict=True) if not m.get("identify_only")]
    assert all(p == m for p, m in kept)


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
    held, asked = inputs(example | {"stage_only": True}), inputs(example | {"identify_only": True})
    assert (bool(held["action_loss_mask"]), bool(held["stage_loss_mask"])) == (False, True)
    assert (bool(asked["action_loss_mask"]), bool(asked["stage_loss_mask"])) == (False, False)
    assert (bool(inputs(example)["action_loss_mask"]), bool(inputs(example)["stage_loss_mask"])) == (True, True)


def _ablation_labels(tmp_path):
    """Recording 3's instruction gives its classes; recording 4's argus doubts, so its classes come from the fixed file;
    recording 5's argus doubts and nothing fixes it."""
    doubted = {"argus": {"matches_given": False, "issues": [{"category": "instruction_mismatch"}]}}
    recs = [
        _labels() | {"argus": {"matches_given": True, "issues": []}},
        _labels() | doubted | {"episode_index": 4, "instruction": "pick lamb and place in box"},
        _labels() | doubted | {"episode_index": 5},
    ]
    labels = tmp_path / "autolabel.jsonl"
    labels.write_text("".join(json.dumps(r) + "\n" for r in recs))
    classes = tmp_path / "instruction_classes.json"
    classes.write_text(json.dumps({"4": {"object": "toy", "container": "bin"}}))
    return labels, classes


@pytest.mark.parametrize(
    ("class_names", "episode", "expected"),
    [(1.0, 3, "pick plush toy"), (1.0, 4, "pick toy"), (0.0, 4, "pick white plush lamb toy")],
)
def test_ablation_prompts_name_the_target_only_as_asked(tmp_path, class_names, episode, expected):
    pytest.importorskip("autolabel_prompts")
    labels, classes = _ablation_labels(tmp_path)
    mix = (("task", 0.0), ("skill", 1.0), ("boxes", 0.0), ("class_names", class_names))
    prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", prompt_mix=mix, classes_path=str(classes))
    outs = [prompter({"episode_index": episode, "frame_index": 30, "prompt": "task"}) for _ in range(100)]
    assert {o["prompt"] for o in outs} == {expected}
    assert not any(o["target_boxes"] for o in outs)


def test_box_ablation_draws_the_target_on_most_frames_and_often_leaves_it_nameless(tmp_path):
    pytest.importorskip("autolabel_prompts")
    labels, classes = _ablation_labels(tmp_path)
    mix = (("task", 0.0), ("skill", 0.1), ("boxes", 0.9), ("nameless", 0.5), ("class_names", 1.0))
    prompter = rena_policy.AutolabelPrompt(str(labels), boxes_in="image", prompt_mix=mix, classes_path=str(classes))
    outs = [prompter({"episode_index": 3, "frame_index": 30, "prompt": "task"}) for _ in range(1000)]
    boxed = [o for o in outs if o["target_boxes"]]
    assert {o["prompt"] for o in outs} == {"pick plush toy", "pick object"}
    assert 0.85 < len(boxed) / len(outs) < 0.95
    assert 0.4 < sum(o["prompt"] == "pick object" for o in boxed) / len(boxed) < 0.6
    assert all(o["target_boxes"] for o in outs if o["prompt"] == "pick object")


def test_only_recordings_with_a_class_for_what_they_pick_and_place_are_kept(tmp_path):
    pytest.importorskip("autolabel_prompts")
    from openpi.training.config import classed_episodes

    labels, classes = _ablation_labels(tmp_path)
    assert classed_episodes(labels, classes) == {3, 4}
