import pytest

from . import prepare_rena_inventory as inv

REC = {"source_key": "renav2_pnp/ep1", "episode_index": 3, "fps": 10, "n_frames": 100, "skills": []}
OTHER = {"source_key": "robot7/renav2_pnp/ep2", "episode_index": 4, "fps": 10, "n_frames": 100, "skills": []}
BOX, MISSED = [0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.6, 0.6]


def recording(moments, views=(), lookalikes=()):
    return {
        "boxes": [
            {"t": t, "cam": cam, "name": name, "box": BOX} for t, name in moments for cam in ("image_0", "image_2")
        ],
        "moments": [{"t": t, "name": name, "agree": ["image_2", "image_0"]} for t, name in moments],
        "lookalikes": {name: [] for name in lookalikes},
        "views": list(views),
    }


def view(t, name, cam, label, why=None):
    box = MISSED if label == "box" else None
    return {"t": t, "name": name, "cam": cam, "label": label, "box": box, "why": why, "p1": "box", "p2": "box"}


def test_view_labels_add_boxes_and_absent_cameras_and_drop_flagged_pairs_and_swapped_robots():
    inventories = {
        "renav2_pnp/ep1": recording(
            [(1.0, "red ball"), (2.0, "red ball"), (1.0, "mug"), (2.0, "mug")],
            [
                view(1.0, "red ball", "image_1", "box"),
                view(2.0, "red ball", "image_1", "none"),
                view(2.0, "mug", "image_1", None, "source label issue"),
            ],
        ),
        "robot7/renav2_pnp/ep2": recording(
            [(1.0, "red ball")], [view(4.0, "towel", "image_1", None, "camera-swap robot")]
        ),
    }
    lines, counts = inv.inventory([REC, OTHER], inventories)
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


def test_without_view_labels_a_moment_keeps_its_agreeing_boxes_and_no_absent_camera_unless_a_look_alike_is_in_view():
    inventories = {"robot7/renav2_pnp/ep2": recording([(1.0, "storage bin"), (1.0, "red can")], lookalikes=["red can"])}
    lines, counts = inv.inventory([REC, OTHER], inventories)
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


def test_a_recordings_inventory_is_read_from_its_label_folder_a_lab_one_under_lab(tmp_path):
    for folder in ("lab/renav2_pnp_10:101", "raw/episode_1", "robot7/episode_2"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "inventory.json").write_text(f'{{"folder": "{folder}"}}')
    keys = ["renav2_pnp_10:101", "raw/robot7/renav2_pnp/episode_1", "robot7/renav2_pnp/episode_2", "robot7/x/episode_3"]
    assert inv.inventories(tmp_path, keys) == {
        "renav2_pnp_10:101": {"folder": "lab/renav2_pnp_10:101"},
        "raw/robot7/renav2_pnp/episode_1": {"folder": "raw/episode_1"},
        "robot7/renav2_pnp/episode_2": {"folder": "robot7/episode_2"},
    }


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
