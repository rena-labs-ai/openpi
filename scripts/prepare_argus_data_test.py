from . import prepare_argus_data as argus


def event(t, end, arm, verb, obj="", dest="", contribution="advancing"):
    return {
        "t_s": t,
        "end_s": end,
        "arm": arm,
        "verb_class": verb,
        "object": obj,
        "carry_phase": f"-> {dest}" if dest else "",
        "contribution": contribution,
    }


def test_an_event_reads_as_rena_phrases_an_argus_phase_without_naming_its_object_twice():
    assert (
        argus.phrase(event(0, 1, "right", "Grasp", "I block", "between fingers")) == "grasp: I block, between fingers"
    )
    assert argus.phrase(event(0, 1, "right", "Carry I block toward row", "I block")) == "carry I block toward row"


def test_the_target_names_each_moving_hand_and_leaves_out_idle_ones():
    events = [
        event(0, 4, "left", "Remain near start", contribution="idle"),
        event(0, 2, "right", "Reach", "mug", "table edge"),
        event(2, 4, "both", "lift", "box"),
    ]
    assert argus.target_at(events, 1.0, "hand") == "right hand reach: mug, table edge"
    assert argus.target_at(events, 3.0, "gripper") == "both grippers lift: box"
    assert argus.target_at(events, 5.0, "hand") == ""


def test_a_target_of_two_moving_arms_describes_the_right_one_first():
    events = [event(0, 2, "left", "Reach", "mug", "table edge"), event(0, 2, "right", "Grasp", "cup")]
    assert argus.target_at(events, 1.0, "gripper") == "right gripper grasp: cup; left gripper reach: mug, table edge"


def test_human_video_prompts_are_its_instructions_and_robot_prompts_add_the_episode_prompt():
    ego = {
        "_rig": "ego_head",
        "episode_prompt": "The worker sewed the strips.",
        "instruction_variants": ["Sew the strips."],
        "tasks": [{"start_s": 0, "end_s": 10, "task": "Sew the first strip"}],
    }
    assert argus.prompts_at(ego, 5) == ["Sew the first strip", "Sew the strips."]
    assert argus.prompts_at(ego | {"_rig": "teleop_arms"}, 12) == ["Sew the strips.", "The worker sewed the strips."]


def test_each_rig_puts_its_scene_camera_in_the_base_slot_and_its_side_cameras_in_the_wrist_slots():
    assert argus.camera_slots(["exo", "left", "right"]) == {
        "exo": "base_0_rgb",
        "left": "left_wrist_0_rgb",
        "right": "right_wrist_0_rgb",
    }
    assert (
        argus.camera_slots(["exo_view", "left_wrist_view", "right_wrist_view"])["left_wrist_view"] == "left_wrist_0_rgb"
    )
    assert argus.camera_slots(["left", "right"]) == {"left": "left_wrist_0_rgb", "right": "right_wrist_0_rgb"}
    assert argus.camera_slots(["exo"]) == {"exo": "base_0_rgb"}
