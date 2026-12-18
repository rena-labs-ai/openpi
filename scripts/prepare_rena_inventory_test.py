import json

import pytest

from . import prepare_rena_inventory as inv

ROBOT, OTHER_ROBOT = "01M6KTM3T6H5BCSZN0REHHSSE5", "01KSTR88FNCZFXBG4CBBCV9T8P"
REC = {"source_key": "renav2_pnp_10:112", "episode_index": 3, "fps": 10, "n_frames": 100, "skills": []}
OTHER = {"source_key": f"{ROBOT}/renav2_pnp/ep2", "episode_index": 4, "fps": 10, "n_frames": 100, "skills": []}
BOX, MISSED = [0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.6, 0.6]


def stored(moments, lookalikes=()):
    return {
        "argus_run": "run1",
        "boxes": [
            {"t": t, "cam": cam, "name": name, "box": BOX} for t, name in moments for cam in ("image_0", "image_2")
        ],
        "moments": [{"t": t, "name": name, "agree": ["image_2", "image_0"]} for t, name in moments],
        "lookalikes": {name: [] for name in lookalikes},
    }


def view(t, name, cam, label, why=None):
    box = MISSED if label == "box" else None
    return {"t": t, "name": name, "cam": cam, "label": label, "box": box, "why": why, "p1": "box", "p2": "box"}


def test_view_labels_add_boxes_and_absent_cameras_and_drop_flagged_pairs_and_swapped_robots():
    inventories = {
        REC["source_key"]: stored(
            [(1.0, "red ball"), (2.0, "red ball"), (1.0, "mug"), (2.0, "mug")],
        )
        | {
            "views": [
                view(1.0, "red ball", "image_1", "box"),
                view(2.0, "red ball", "image_1", "none"),
                view(2.0, "mug", "image_1", None, "source label issue"),
            ]
        },
        OTHER["source_key"]: stored([(1.0, "red ball")]) | {"views": []},
        f"{ROBOT}/renav2_pnp/ep9": stored([]) | {"views": [view(4.0, "towel", "image_1", None, "camera-swap robot")]},
        "renav2_pnp_10:113": stored([]) | {"views": [view(4.0, "towel", "image_1", None, "camera-swap robot")]},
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


def test_without_view_labels_a_moment_keeps_its_agreeing_boxes_and_no_absent_camera():
    lines, counts = inv.inventory([REC, OTHER], {OTHER["source_key"]: stored([(1.0, "storage bin")])})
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


def test_a_name_with_a_look_alike_in_the_recording_has_no_moment():
    inventories = {OTHER["source_key"]: stored([(1.0, "red can"), (1.0, "mug")], lookalikes=["red can"])}
    lines, _ = inv.inventory([REC, OTHER], inventories)
    assert [m["name"] for line in lines for m in line["moments"]] == ["mug"]


def test_the_robot_of_a_raw_recording_is_its_robot_and_a_lab_recording_has_none():
    keys = [f"{ROBOT}/renav2_pnp/ep2", f"raw/{ROBOT}/renav2_pnp/ep3", "renav2_pnp_10:112", "lab/renav2_pnp_12:101"]
    assert [inv.robot(key) for key in keys] == [ROBOT, ROBOT, None, None]


def test_records_whose_source_key_starts_with_raw_or_lab_are_left_out():
    records = [
        {"source_key": f"{ROBOT}/renav2_pnp/ep2"},
        {"source_key": "renav2_pnp_10:112"},
        {"source_key": f"raw/{OTHER_ROBOT}/renav2_pnp/ep3"},
        {"source_key": "lab/renav2_pnp_12:101"},
    ]
    assert inv.by_recording(records) == {
        (ROBOT, "ep2"): {"source_key": f"{ROBOT}/renav2_pnp/ep2"},
        ("lab", "renav2_pnp_10:112"): {"source_key": "renav2_pnp_10:112"},
    }


def test_a_records_inventory_is_read_from_its_label_folder_left_out_when_from_another_argus_run_and_must_exist(
    tmp_path,
):
    for folder, run in (("lab/renav2_pnp_10:112", "run1"), (f"{ROBOT}/ep2", "run1"), (f"{ROBOT}/ep3", "run0")):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "inventory.json").write_text(json.dumps({"folder": folder, "argus_run": run}))
    records = [
        {"source_key": key, "argus_run": "run1"}
        for key in (
            "renav2_pnp_10:112",
            f"{ROBOT}/renav2_pnp/ep2",
            f"{ROBOT}/renav2_pnp/ep3",
            f"{ROBOT}/renav2_pnp/ep4",
        )
    ]
    assert inv.inventories(tmp_path, records) == {
        "renav2_pnp_10:112": {"folder": "lab/renav2_pnp_10:112", "argus_run": "run1"},
        f"{ROBOT}/renav2_pnp/ep2": {"folder": f"{ROBOT}/ep2", "argus_run": "run1"},
    }
    with pytest.raises(FileNotFoundError):
        inv.inventories(tmp_path, [*records, {"source_key": f"{ROBOT}/renav2_pnp/ep4", "argus_run": "run1"}])
    with pytest.raises(FileNotFoundError):
        inv.inventories(tmp_path, records[2:])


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
