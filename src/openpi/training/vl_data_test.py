import json
import zipfile

import numpy as np
from PIL import Image

from openpi import transforms
from openpi.models import tokenizer
from openpi.training import vl_data


def test_vl_samples_fill_the_base_camera_and_learn_no_actions(tmp_path):
    (tmp_path / "images").mkdir()
    Image.fromarray(np.full((30, 40, 3), 200, np.uint8)).save(tmp_path / "images" / "a.jpg")
    (tmp_path / "samples.jsonl").write_text(
        json.dumps({"image": "images/a.jpg", "prompt": "detect cup", "target": "<loc0001>" * 4}) + "\n"
    )
    sample = vl_data.VLInputs(action_horizon=50, action_dim=7)(vl_data.VLDataset(tmp_path)[0])
    assert sample["image"]["base_0_rgb"].shape == (30, 40, 3)
    assert not sample["image"]["left_wrist_0_rgb"].any()
    assert sample["image_mask"]["base_0_rgb"]
    assert not sample["image_mask"]["right_wrist_0_rgb"]
    assert not sample["action_loss_mask"]
    assert sample["actions"].shape == (50, 7)
    assert (sample["prompt"], sample["annotation"]) == ("detect cup", "<loc0001>" * 4)


def test_a_vl_prompt_carries_no_state_where_robot_prompts_do(tmp_path):
    (tmp_path / "images").mkdir()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / "images" / "a.jpg")
    (tmp_path / "samples.jsonl").write_text(
        json.dumps({"image": "images/a.jpg", "prompt": "detect cup", "target": "<loc0001>" * 4}) + "\n"
    )
    paligemma = tokenizer.PaligemmaTokenizer(max_len=64)
    tokenize = transforms.TokenizePrompt(paligemma, discrete_state_input=True)
    sample = tokenize(vl_data.VLInputs(action_horizon=4, action_dim=7)(vl_data.VLDataset(tmp_path)[0]))
    ids = sample["tokenized_prompt"][sample["tokenized_prompt_mask"]].tolist()
    assert paligemma._tokenizer.decode(ids) == "Task: detect cup;\nAction: "  # noqa: SLF001


def test_a_mixed_epoch_holds_every_robot_frame_once_and_its_share_of_vl_samples():
    robot, vl = [("robot", i) for i in range(4500)], [("vl", i) for i in range(10)]
    mixed = vl_data.MixedDataset(robot, [vl], share=0.1, seed=0)
    drawn = [mixed[i] for i in range(len(mixed))]
    assert len(mixed) == 5000
    assert [d for d in drawn if d[0] == "robot"] == robot
    assert sum(d[0] == "vl" for d in drawn) == 500
    assert drawn == [mixed[i] for i in range(len(mixed))]


def test_mixed_dataset_draws_its_vl_sources_by_weight():
    robot = [("robot", i) for i in range(6000)]
    a, b = [("a", i) for i in range(10)], [("b", i) for i in range(10)]
    mixed = vl_data.MixedDataset(robot, [a, b], share=0.5, seed=0, weights=[3, 1])
    drawn = [mixed[i][0] for i in range(len(mixed))]
    assert 2.5 < drawn.count("a") / drawn.count("b") < 3.5


def test_a_sample_shot_by_several_cameras_fills_their_slots_and_masks_the_rest(tmp_path):
    (tmp_path / "images").mkdir()
    Image.fromarray(np.full((20, 30, 3), 50, np.uint8)).save(tmp_path / "images" / "l.jpg")
    Image.fromarray(np.full((40, 30, 3), 200, np.uint8)).save(tmp_path / "images" / "r.jpg")
    (tmp_path / "samples.jsonl").write_text(
        json.dumps(
            {
                "images": {"left_wrist_0_rgb": "images/l.jpg", "right_wrist_0_rgb": "images/r.jpg"},
                "prompt": "fold the towel",
                "target": "left gripper grasp: towel",
            }
        )
        + "\n"
    )
    sample = vl_data.VLInputs(action_horizon=4, action_dim=7)(vl_data.VLDataset(tmp_path)[0])
    assert sample["image"]["right_wrist_0_rgb"].shape == (40, 30, 3)
    assert 190 < sample["image"]["right_wrist_0_rgb"].mean() < 210
    assert not sample["image"]["base_0_rgb"].any()
    assert {k: bool(v) for k, v in sample["image_mask"].items()} == {
        "base_0_rgb": False,
        "left_wrist_0_rgb": True,
        "right_wrist_0_rgb": True,
        "grounded_rgb": False,
    }


def test_a_packed_set_reads_its_images_from_its_zip_including_from_its_held_out_folder(tmp_path):
    (tmp_path / "val").mkdir()
    buf = __import__("io").BytesIO()
    Image.fromarray(np.full((10, 12, 3), 120, np.uint8)).save(buf, "JPEG")
    with zipfile.ZipFile(tmp_path / "images.zip", "w") as z:
        z.writestr("images/a.jpg", buf.getvalue())
    sample = {"prompt": "detect cup", "target": "<loc0001>" * 4}
    (tmp_path / "samples.jsonl").write_text(json.dumps(sample | {"image": "images/a.jpg"}) + "\n")
    (tmp_path / "val" / "samples.jsonl").write_text(json.dumps(sample | {"image": "../images/a.jpg"}) + "\n")
    for root in (tmp_path, tmp_path / "val"):
        image = vl_data.VLDataset(root)[0]["image"]["base_0_rgb"]
        assert image.shape == (10, 12, 3)
        assert 110 < image.mean() < 130


def test_box_fractions_reads_back_the_box_loc_box_wrote():
    from autolabel_prompts import loc_box

    box = [0.25, 0.5, 0.5, 0.75]
    np.testing.assert_allclose(vl_data.box_fractions(loc_box(box, (640, 480), 224), (640, 480)), box, atol=0.01)


def _magenta_extent(drawn: np.ndarray, image: np.ndarray) -> list[float] | None:
    ys, xs = np.nonzero((drawn != image).any(-1))
    if not len(xs):
        return None
    assert (drawn[ys, xs] == (255, 0, 255)).all()
    h, w = image.shape[:2]
    return [xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h]


def test_an_overlay_outlines_a_jittered_copy_of_the_box_and_targets_the_clean_box_then_the_name():
    image = np.full((480, 640, 3), 100, np.uint8)
    box = [0.25, 0.5, 0.5, 0.75]
    sample = {"prompt": "detect red mug", "target": "...", "name": "red mug", "boxes": {"image": box}}
    rng = np.random.default_rng(0)
    for _ in range(20):
        images, prompt, target = vl_data.overlay(sample, {"base_0_rgb": image}, rng)
        assert (prompt, target) == ("detect the outlined object", "<loc0512><loc0256><loc0704><loc0512> red mug")
        extent = _magenta_extent(images["base_0_rgb"], image)
        # within the jitter: a tenth of the box's size each way for the centre and for the size
        np.testing.assert_allclose(extent, box, atol=0.25 * 0.2 + 0.01)
    assert vl_data.overlay({"prompt": "detect cup", "target": "<loc0001>" * 4}, {"base_0_rgb": image}, rng) is None


def test_an_overlay_of_several_cameras_outlines_one_or_two_and_targets_every_view_in_the_views_order():
    slots = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    images = {slot: np.full((480, 640, 3), 100, np.uint8) for slot in slots}
    sample = {
        "name": "towel",
        "boxes": {"right_wrist_0_rgb": [0.0, 0.5, 0.5, 1.0], "base_0_rgb": [0.25, 0.5, 0.5, 0.75]},
        "views": {"Scene": "base_0_rgb", "Left wrist": "left_wrist_0_rgb", "Right wrist": "right_wrist_0_rgb"},
    }
    rng = np.random.default_rng(0)
    outlined = []
    for _ in range(40):
        shown, prompt, target = vl_data.overlay(sample, images, rng)
        assert prompt == "detect the outlined object"
        assert target == (
            "Scene: <loc0512><loc0256><loc0704><loc0512> Right wrist: <loc0512><loc0000><loc0896><loc0512> "
            "Left wrist:⟦ none⟧; towel"
        )
        outlined.append(sum(_magenta_extent(shown[s], images[s]) is not None for s in images))
    assert set(outlined) == {1, 2}


def test_a_multi_view_sample_targets_its_views_in_view_order_whatever_order_it_was_saved_in(tmp_path):
    from autolabel_prompts import loc_box

    (tmp_path / "images").mkdir()
    slots = ("left_wrist_0_rgb", "right_wrist_0_rgb", "base_0_rgb")
    for slot in slots:
        Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(tmp_path / "images" / f"{slot}.jpg")
    sample = {
        "images": {slot: f"images/{slot}.jpg" for slot in slots},
        "prompt": "detect cup",
        "target": "Left wrist: <loc0000><loc0000><loc0000><loc0000> Right wrist: <loc0000><loc0000><loc0000><loc0000>",
        "name": "cup",
        "boxes": {"left_wrist_0_rgb": [0.0, 0.0, 0.5, 0.5], "right_wrist_0_rgb": [0.5, 0.5, 1.0, 1.0]},
        "views": {"Scene": "base_0_rgb", "Left wrist": "left_wrist_0_rgb", "Right wrist": "right_wrist_0_rgb"},
    }
    (tmp_path / "samples.jsonl").write_text(json.dumps(sample) + "\n")
    left, right = (loc_box(sample["boxes"][f"{side}_wrist_0_rgb"], (640, 480), 224) for side in ("left", "right"))
    assert vl_data.VLDataset(tmp_path)[0]["annotation"] == f"Scene:⟦ none⟧ Right wrist: {right} Left wrist: {left}"


def test_a_set_asks_its_named_and_boxed_samples_as_overlays_at_its_overlay_share(tmp_path):
    (tmp_path / "images").mkdir()
    Image.fromarray(np.full((480, 640, 3), 100, np.uint8)).save(tmp_path / "images" / "a.jpg")
    boxed = {"image": "images/a.jpg", "prompt": "detect red mug", "target": "<loc0512><loc0256><loc0704><loc0512>"}
    (tmp_path / "samples.jsonl").write_text(
        json.dumps(boxed | {"name": "red mug", "boxes": {"image": [0.25, 0.5, 0.5, 0.75]}})
        + "\n"
        + json.dumps(boxed)
        + "\n"
    )
    never, always, half = (vl_data.VLDataset(tmp_path, overlay=p) for p in (0.0, 1.0, 0.5))
    assert [never[i]["prompt"] for i in (0, 1)] == ["detect red mug", "detect red mug"]
    assert [always[i]["prompt"] for i in (0, 1)] == ["detect the outlined object", "detect red mug"]
    assert always[0]["annotation"] == "<loc0512><loc0256><loc0704><loc0512> red mug"
    asked = sum(half[0]["prompt"] == "detect the outlined object" for _ in range(200))
    assert 70 < asked < 130


def test_a_multi_view_sample_writes_its_absent_cameras_as_none_in_its_target_and_its_overlays(tmp_path):
    (tmp_path / "images").mkdir()
    slots = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    for slot in slots:
        Image.fromarray(np.zeros((480, 640, 3), np.uint8)).save(tmp_path / "images" / f"{slot}.jpg")
    sample = {
        "images": {slot: f"images/{slot}.jpg" for slot in slots},
        "prompt": "detect red mug",
        "target": "Right: <loc0512><loc0256><loc0704><loc0512> Left: none Wrist:⟦ none⟧",
        "name": "red mug",
        "boxes": {"base_0_rgb": [0.25, 0.5, 0.5, 0.75]},
        "absent": ["right_wrist_0_rgb"],
        "views": {"Right": "base_0_rgb", "Left": "right_wrist_0_rgb", "Wrist": "left_wrist_0_rgb"},
    }
    (tmp_path / "samples.jsonl").write_text(json.dumps(sample) + "\n")
    assert vl_data.VLDataset(tmp_path)[0]["annotation"] == sample["target"]
    assert vl_data.VLDataset(tmp_path, overlay=1.0)[0]["annotation"] == f"{sample['target']}; red mug"
