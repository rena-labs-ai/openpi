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


def test_mixed_dataset_draws_about_its_share_from_the_vl_data():
    robot, vl = [("robot", i) for i in range(5000)], [("vl", i) for i in range(10)]
    mixed = vl_data.MixedDataset(robot, [vl], share=0.1, seed=0)
    drawn = [mixed[i] for i in range(len(mixed))]
    assert len(mixed) == 5000
    assert 0.08 < sum(d[0] == "vl" for d in drawn) / len(drawn) < 0.12
    assert drawn == [mixed[i] for i in range(len(mixed))]  # fixed per index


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


def test_a_detect_sample_turned_into_an_identification_draws_its_own_box_and_asks_its_name():
    from autolabel_prompts import loc_box

    image = np.full((480, 640, 3), 100, np.uint8)
    box = [0.25, 0.5, 0.5, 0.75]
    sample = {"prompt": "detect red mug", "target": loc_box(box, (640, 480), 224)}
    np.testing.assert_allclose(vl_data.box_fractions(sample["target"], (640, 480)), box, atol=0.01)
    images, prompt, target = vl_data.identification(sample, {"base_0_rgb": image})
    assert (prompt, target) == ("identify the boxed object", "red mug")
    drawn = images["base_0_rgb"] != image
    ys, xs = np.nonzero(drawn.any(-1))
    np.testing.assert_allclose([xs.min() / 640, ys.min() / 480, xs.max() / 640, ys.max() / 480], box, atol=0.01)
    assert vl_data.identification({"prompt": "point to the cup", "target": "<loc0001><loc0002>"}, {"x": image}) is None
