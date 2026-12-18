import json

from . import prepare_dense_data as dense

ROBOT = "01M6KTM3T6H5BCSZN0REHHSSE5"
KEY = f"{ROBOT}/renav2_pnp/ep1"
RIGHT, LEFT, WRIST = [0.25, 0.5, 0.5, 0.75], [0.0, 0.5, 0.5, 1.0], [0.5, 0.0, 1.0, 0.5]


def box(t, cam, name, b):
    return {"t": t, "cam": cam, "name": name, "box": b}


def moment(t, name, agree):
    return {"t": t, "name": name, "agree": agree}


def test_a_moment_targets_its_box_its_absent_camera_as_none_and_its_unlabelled_camera_out_of_the_loss():
    moment = {"t": 2.0, "name": "red mug", "boxes": {"image_0": RIGHT}, "absent": ["image_2"]}
    saved = {(cam, 2.0): (f"images/{cam}.jpg", (640, 480)) for cam in ("image_0", "image_1", "image_2")}
    assert dense.rena_mv_sample(KEY, moment, saved) == {
        "images": {
            "base_0_rgb": "images/image_0.jpg",
            "left_wrist_0_rgb": "images/image_1.jpg",
            "right_wrist_0_rgb": "images/image_2.jpg",
        },
        "prompt": "detect red mug",
        "target": "Right: <loc0512><loc0256><loc0704><loc0512> Left: none Wrist:⟦ none⟧",
        "name": "red mug",
        "boxes": {"base_0_rgb": RIGHT},
        "absent": ["right_wrist_0_rgb"],
        "views": {"Right": "base_0_rgb", "Left": "right_wrist_0_rgb", "Wrist": "left_wrist_0_rgb"},
        "episode": KEY,
        "t": 2.0,
    }
    del saved[("image_1", 2.0)]
    assert dense.rena_mv_sample(KEY, moment, saved) is None


def test_a_camera_whose_box_the_others_do_not_agree_with_is_left_unknown_and_a_moment_left_no_box_is_dropped():
    boxes = [
        *(box(0.0, cam, "mug", b) for cam, b in (("image_0", RIGHT), ("image_1", WRIST), ("image_2", LEFT))),
        *(box(2.0, cam, "mug", b) for cam, b in (("image_0", RIGHT), ("image_1", WRIST))),
        *(box(4.0, cam, "mug", b) for cam, b in (("image_0", RIGHT), ("image_1", WRIST), ("image_2", LEFT))),
        *(box(0.0, cam, "cup", b) for cam, b in (("image_0", RIGHT), ("image_2", LEFT))),
        box(0.0, "image_1", "towel", WRIST),
        box(0.0, "image_0", "plate", RIGHT),
    ]
    inventory = {
        "boxes": boxes,
        "moments": [
            moment(0.0, "mug", ["image_0", "image_2"]),
            moment(2.0, "mug", []),
            moment(4.0, "mug", ["image_0", "image_2"]),
            moment(0.0, "cup", ["image_0", "image_2"]),
        ],
        "lookalikes": {"cup": []},
        "views": [
            {"t": 4.0, "name": "mug", "cam": "image_1", "label": "none", "box": None, "why": None},
            {"t": 0.0, "name": "plate", "cam": "image_1", "label": None, "box": None, "why": "source label issue"},
        ],
    }
    moments, counts = dense.rena_moments(KEY, inventory, set())
    assert moments == [
        {"t": 0.0, "name": "mug", "boxes": {"image_0": RIGHT, "image_2": LEFT}, "absent": []},
        {"t": 0.0, "name": "towel", "boxes": {"image_1": WRIST}, "absent": []},
        {"t": 4.0, "name": "mug", "boxes": {"image_0": RIGHT, "image_2": LEFT}, "absent": ["image_1"]},
    ]
    assert counts == {"doubtful": 1, "dropped": 1, "no box": 2}


def test_rena_mv_joins_each_key_to_its_recordings_train_record_but_those_of_a_raw_or_lab_source_key(tmp_path):
    keys = {
        f"{ROBOT}/renav2_pnp/ep1": (f"{ROBOT}/renav2_pnp/ep1", 0),
        "lab/renav2_pnp_10:112": ("renav2_pnp_10:112", 1),
        f"raw/{ROBOT}/renav2_pnp/ep3": (f"raw/{ROBOT}/renav2_pnp/ep3", 2),
        "lab/renav2_pnp_12:101": ("lab/renav2_pnp_12:101", 3),
        f"{ROBOT}/renav2_pnp/ep5": (f"{ROBOT}/renav2_pnp/ep5", 4),
    }
    for folder in (f"{ROBOT}/ep1", "lab/renav2_pnp_10:112", "raw/ep3", "lab/renav2_pnp_12:101", f"{ROBOT}/ep5"):
        (tmp_path / folder).mkdir(parents=True)
        inventory = {
            "argus_run": "run1",
            "boxes": [box(2.0, "image_1", folder, WRIST)],
            "moments": [],
            "lookalikes": {},
        }
        (tmp_path / folder / "inventory.json").write_text(json.dumps(inventory))
    records = [{"source_key": s, "episode_index": i, "argus_run": "run1"} for s, i in keys.values()]
    moments, counts = dense.rena_mv_moments(tmp_path, keys, records, train={0, 1, 2, 3})
    assert moments == {
        f"{ROBOT}/renav2_pnp/ep1": [{"t": 2.0, "name": f"{ROBOT}/ep1", "boxes": {"image_1": WRIST}, "absent": []}],
        "lab/renav2_pnp_10:112": [
            {"t": 2.0, "name": "lab/renav2_pnp_10:112", "boxes": {"image_1": WRIST}, "absent": []}
        ],
    }
    assert counts == {"doubtful": 0, "dropped": 0, "no box": 0}
