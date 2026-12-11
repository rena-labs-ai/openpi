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
