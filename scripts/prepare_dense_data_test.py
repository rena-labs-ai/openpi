from . import prepare_dense_data as dense
from .prepare_rena_inventory import ViewLabels

KEY = "robot7/renav2_pnp/ep1"
RIGHT, LEFT, WRIST = [0.25, 0.5, 0.5, 0.75], [0.0, 0.5, 0.5, 1.0], [0.5, 0.0, 1.0, 0.5]


def box(t, cam, name, b):
    return {"t": t, "cam": cam, "name": name, "box": b}


def row(t, name, agree, *, lookalike=False):
    return {"key": KEY, "t": t, "name": name, "agree": agree, "lookalike": lookalike}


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
    multiview = {
        (KEY, r["t"], r["name"]): r
        for r in (
            row(0.0, "mug", ["image_0", "image_2"]),
            row(2.0, "mug", []),
            row(4.0, "mug", ["image_0", "image_2"]),
            row(0.0, "cup", ["image_0", "image_2"], lookalike=True),
        )
    }
    labels = ViewLabels(
        [
            {"key": KEY, "t": 4.0, "name": "mug", "cam": "image_1", "label": "none", "box": None, "why": None},
            {
                "key": KEY,
                "t": 0.0,
                "name": "plate",
                "cam": "image_1",
                "label": None,
                "box": None,
                "why": "source label issue",
            },
        ]
    )
    moments, counts = dense.rena_moments(KEY, boxes, multiview, labels)
    assert moments == [
        {"t": 0.0, "name": "mug", "boxes": {"image_0": RIGHT, "image_2": LEFT}, "absent": []},
        {"t": 0.0, "name": "towel", "boxes": {"image_1": WRIST}, "absent": []},
        {"t": 4.0, "name": "mug", "boxes": {"image_0": RIGHT, "image_2": LEFT}, "absent": ["image_1"]},
    ]
    assert counts == {"doubtful": 1, "dropped": 1, "no box": 2}
