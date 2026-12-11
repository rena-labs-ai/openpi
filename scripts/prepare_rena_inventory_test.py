import pytest

from . import prepare_rena_inventory as inv

REC = {"source_key": "renav2_pnp/ep1", "episode_index": 3, "fps": 10, "n_frames": 100, "skills": []}
OTHER = {"source_key": "robot7/renav2_pnp/ep2", "episode_index": 4, "fps": 10, "n_frames": 100, "skills": []}
BOX, MISSED = [0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.6, 0.6]


def row(key, t, name):
    boxes = {"image_0": BOX, "image_2": BOX}
    return {"key": key, "t": t, "name": name, "boxes": boxes, "agree": ["image_2", "image_0"], "lookalike": False}


def view(key, t, name, cam, label, why=None):
    box = MISSED if label == "box" else None
    return {"key": key, "t": t, "name": name, "cam": cam, "label": label, "box": box, "why": why}


def test_view_labels_add_boxes_and_absent_cameras_and_drop_flagged_pairs_and_swapped_robots():
    multiview = [
        row("lab/renav2_pnp/ep1", 1.0, "red ball"),
        row("lab/renav2_pnp/ep1", 2.0, "red ball"),
        row("lab/renav2_pnp/ep1", 1.0, "mug"),
        row("lab/renav2_pnp/ep1", 2.0, "mug"),
        row("robot7/renav2_pnp/ep2", 1.0, "red ball"),
    ]
    views = [
        view("lab/renav2_pnp/ep1", 1.0, "red ball", "image_1", "box"),
        view("lab/renav2_pnp/ep1", 2.0, "red ball", "image_1", "none"),
        view("lab/renav2_pnp/ep1", 2.0, "mug", "image_1", None, "source label issue"),
        view("robot7/renav2_pnp/ep9", 4.0, "towel", "image_1", None, "camera-swap robot"),
    ]
    lines, counts = inv.inventory(multiview, [REC, OTHER], views)
    assert lines == [
        {
            "episode_index": 3,
            "moments": [
                {
                    "frame": 10,
                    "name": "red ball",
                    "boxes": {"image_0": BOX, "image_1": MISSED, "image_2": BOX},
                    "absent": [],
                    "graspable": True,
                },
                {
                    "frame": 20,
                    "name": "red ball",
                    "boxes": {"image_0": BOX, "image_2": BOX},
                    "absent": ["image_1"],
                    "graspable": True,
                },
            ],
        }
    ]
    assert counts == {"box": 1, "absent": 1, "dropped": 3}


def test_without_view_labels_every_moment_keeps_its_agreeing_boxes_and_no_absent_camera():
    lines, counts = inv.inventory([row("robot7/renav2_pnp/ep2", 1.0, "storage bin")], [REC, OTHER])
    assert lines == [
        {
            "episode_index": 4,
            "moments": [
                {
                    "frame": 10,
                    "name": "storage bin",
                    "boxes": {"image_0": BOX, "image_2": BOX},
                    "absent": [],
                    "graspable": False,
                }
            ],
        }
    ]
    assert counts == {"box": 0, "absent": 0, "dropped": 0}


def test_a_category_is_the_kind_of_object_a_name_ends_in_or_names():
    names = {
        "mesh trash can",
        "soda can",
        "pink plush owl",
        "brown teddy bear",
        "plush zebra toy",
        "red apple toy",
        "green slippers",
        "slipper",
        "pint glass",
        "Cardboard Box",
    }
    assert inv.categories(names) == {
        "mesh trash can": "trash can",
        "soda can": "can",
        "pink plush owl": "plush",
        "brown teddy bear": "plush",
        "plush zebra toy": "plush",
        "red apple toy": "toy",
        "green slippers": "slipper",
        "slipper": "slipper",
        "pint glass": "glass",
        "Cardboard Box": "box",
    }


def moment(frame, name):
    return {"frame": frame, "name": name}


def test_a_moment_weighs_1_over_the_root_of_its_categorys_share_scaled_to_a_mean_frame_scale_of_1():
    # the box is drawn on 1.5 of the 2 frames' draws and the ball on 0.5: raw weights 2/sqrt(3) and 2, whose frame means
    # add up to 1 + sqrt(3), so all are scaled by 2/(1 + sqrt(3))
    lines = [{"episode_index": 3, "moments": [moment(0, "cardboard box"), moment(0, "red ball"), moment(10, "box")]}]
    weighed = inv.weigh(lines)
    assert weighed == [
        {
            "episode_index": 3,
            "moments": [
                {"frame": 0, "name": "cardboard box", "category": "box", "weight": 0.8453},
                {"frame": 0, "name": "red ball", "category": "ball", "weight": 1.4641},
                {"frame": 10, "name": "box", "category": "box", "weight": 0.8453},
            ],
        }
    ]
    box, ball, alone = (m["weight"] for m in weighed[0]["moments"])
    assert pytest.approx(1.0, abs=1e-4) == ((box + ball) / 2 + alone) / 2


def test_a_rare_frames_scale_is_capped_and_the_common_frames_make_up_the_mean():
    lines = [
        {"episode_index": 1, "moments": [moment(f, "cardboard box") for f in range(24)]},
        {"episode_index": 2, "moments": [moment(0, "red ball")]},
    ]
    weights = {m["name"]: m["weight"] for line in inv.weigh(lines) for m in line["moments"]}
    # the ball is sqrt(24) times as heavy as the box; its frame scales by the cap, 4, and the 24 box frames by 21/24
    assert weights == {"cardboard box": 0.875, "red ball": 4.2866}
    assert (24 * min(4.0, weights["cardboard box"]) + min(4.0, weights["red ball"])) / 25 == 1.0
