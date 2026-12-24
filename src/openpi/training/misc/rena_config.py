"""Rena configs: pi0.5 fine-tuned on rena-autolabel's datasets, co-trained for grounding."""

from typing import TYPE_CHECKING

from autolabel_prompts import Mix
import flax.nnx as nnx

import openpi.models.pi0_config as pi0_config
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders

if TYPE_CHECKING:
    from openpi.training.config import TrainConfig

# The Argus sets filmed by several cameras: a scene camera and a wrist camera per arm, or a camera per gripper.
# galaxea's labels are CC BY-NC-SA: for experiments only, to drop before training a production model.
ARGUS_MULTI_CAMERA = ("abc130k", "fastumi", "galaxea", "habit", "molmo", "realomin")
# Each Pantheon set's weight within the grounding configs' Pantheon share (galaxea: experiments only, as above).
PANTHEON_WEIGHTS = {
    "molmo": 0.27,
    "realomin": 0.18,
    "abc130k": 0.12,
    "galaxea": 0.12,
    "habit": 0.08,
    "fastumi": 0.07,
    "openaoe": 0.05,
    "genhumanego": 0.05,
    "egocentric100k": 0.05,
}
# The grounding configs' robot-frame prompts: mostly box prompts, as the deployed grounder sends them, of which more
# name the target by its box alone.
GROUNDING_MIX = Mix(task=0.05, skill=0.15, boxes=0.80, nameless=0.375)
# The deployed grounder boxes the target on the wrist camera in every eval trial, on the right 92% and the left 76%.
GROUNDING_BOX_DROPOUT = {"image_0": 0.15, "image_2": 0.15, "image_1": 0.05}
# Overlay 3%, swap 2% and detect 1% of all training samples. Overlay fits 88% of the robot frames, detect 5.4% and swap
# 2.1%, all of them detect frames: swap reaches at most 1.9% of all samples even drawn alone, so detect is set for its
# 1% and swap takes the rest of the draw, 1.5%.
GROUNDING_TASKS = {"overlay": 0.04, "swap": 0.78, "detect": 0.18}
# The grounding tasks' inventory: the moments with rena-al's missing-view labels and category weights.
GROUNDING_INVENTORY = "inventory_views.jsonl"


# rena-autolabel's exclusions/v3.csv: recorded under coloured light, with a balloon in the scene, or too slow.
EXCLUDED_RECORDINGS = (
    "01M2QZ4AFHE1WSSNCNH3RN3H69/renav2_pnp/episode_20261023_164251",
    "01M2QZ4AFHE1WSSNCNH3RN3H69/renav2_pnp/episode_20261023_165804",
    "01M2QZ4AFHE1WSSNCNH3RN3H69/renav2_pnp/episode_20261023_175346",
    "lab/renav2_pnp_10:101",
    "lab/renav2_pnp_10:103",
    "lab/renav2_pnp_10:106",
    "lab/renav2_pnp_10:114",
    "lab/renav2_pnp_10:116",
    "lab/renav2_pnp_10:118",
    "lab/renav2_pnp_10:119",
    "lab/renav2_pnp_10:123",
    "lab/renav2_pnp_10:124",
    "lab/renav2_pnp_10:126",
    "lab/renav2_pnp_10:135",
    "lab/renav2_pnp_10:137",
    "lab/renav2_pnp_10:139",
    "lab/renav2_pnp_10:145",
    "lab/renav2_pnp_10:146",
    "lab/renav2_pnp_10:149",
    "lab/renav2_pnp_10:150",
    "lab/renav2_pnp_10:152",
    "lab/renav2_pnp_10:153",
    "lab/renav2_pnp_10:157",
    "lab/renav2_pnp_10:158",
    "lab/renav2_pnp_10:159",
    "lab/renav2_pnp_10:160",
    "lab/renav2_pnp_10:161",
    "lab/renav2_pnp_10:164",
    "lab/renav2_pnp_10:23",
    "lab/renav2_pnp_10:26",
    "lab/renav2_pnp_10:28",
    "lab/renav2_pnp_10:33",
    "lab/renav2_pnp_10:42",
    "lab/renav2_pnp_10:43",
    "lab/renav2_pnp_10:46",
    "lab/renav2_pnp_10:51",
    "lab/renav2_pnp_10:53",
    "lab/renav2_pnp_10:70",
    "lab/renav2_pnp_11:18",
    "lab/renav2_pnp_11:19",
    "lab/renav2_pnp_11:20",
    "lab/renav2_pnp_11:21",
    "lab/renav2_pnp_11:23",
    "lab/renav2_pnp_11:6",
    "lab/renav2_pnp_2:230",
    "lab/renav2_pnp_2:239",
    "lab/renav2_pnp_2:240",
    "lab/renav2_pnp_2:241",
    "lab/renav2_pnp_2:242",
    "lab/renav2_pnp_2:243",
    "lab/renav2_pnp_2:251",
    "lab/renav2_pnp_2:254",
)


def _rena_grounding(
    name: str,
    *,
    lora: bool = False,
    repo_ids: tuple[str, ...] = ("rena/rena_autolabel_v6_interp",),
    asset_id: str = "rena/rena_autolabel_v6_interp",
) -> "TrainConfig":
    """Fine-tuning of pi0.5 on rena-autolabel's dataset with the stage head as rena-training trains it, co-trained for
    grounding: the backbone also learns the frames' annotations and the vision-language datasets' answers while the
    flow loss trains it too, at TRI's weight. The state is in the prompt, left out of a fifth of training prompts;
    actions are relative to the last command, normalised per step of the chunk.

    The robot frames are mostly prompted with boxes drawn on the images, some cameras' boxes left out as the deployed
    grounder misses them, and a few frames teach the backbone to locate objects (rena_policy.TASKS). The VL share is on
    boxes with names (Pantheon's and our episodes' dense inventory boxes, RoboRefIt, RefCOCO), 30% of them asked as
    overlays, beside the Pantheon subtask sets and RoboPoint's object points. Within the VL share: Pantheon 40% (each set
    by PANTHEON_WEIGHTS, a quarter its subtask set and three quarters its dense boxes), RoboRefIt and our dense boxes on
    all three cameras (vl/dense_rena_mv) 20% each, RoboPoint objects and RefCOCO 10% each.

    A pick-and-place recording's pick prompt is as production's pick episodes train it, running a second past pick
    done with its action chunks held there. On v6, 41k steps are an epoch: 1,163,834 training frames and their tenth of
    VL samples, 32 a batch.

    lora: the Gemma backbone trains through rank-32 LoRA at ten times the learning rate, the vision encoder, action
    expert and heads in full."""
    # Import here to avoid circular imports.
    from openpi.training.config import AssetsConfig
    from openpi.training.config import DataConfig
    from openpi.training.config import LeRobotRenaDataConfig
    from openpi.training.config import TrainConfig

    pantheon = {}
    for d, w in PANTHEON_WEIGHTS.items():
        multi = d in ARGUS_MULTI_CAMERA
        share = 0.4 * w / sum(PANTHEON_WEIGHTS.values())
        pantheon[f"vl/argus_{d}_allcams" if multi else f"vl/argus_{d}"] = share / 4
        pantheon[f"vl/dense_{d}_mv" if multi else f"vl/dense_{d}"] = share * 3 / 4
    vl = {"vl/roborefit_train": 0.2, "vl/dense_rena_mv": 0.2, "vl/robopoint_object": 0.1, "vl/refcoco": 0.1} | pantheon
    model = pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="gemma_2b_lora32" if lora else "gemma_2b",
        action_horizon=50,
        num_stage_classes=7,  # len(rena_task_grammar.STAGES)
        discrete_state_input=True,
        language_targets=True,
    )
    return TrainConfig(
        name=name,
        model=model,
        freeze_filter=model.get_freeze_filter() if lora else nnx.Nothing(),
        data=LeRobotRenaDataConfig(
            repo_ids=repo_ids,
            exclude_source_keys=EXCLUDED_RECORDINGS,
            assets=AssetsConfig(asset_id=asset_id),
            base_config=DataConfig(prompt_from_task=True),
            state_dropout=0.2,
            vl_datasets=tuple(vl),
            vl_share=0.1,
            vl_weights=tuple(vl.values()),
            prompt_mix=GROUNDING_MIX,
            box_dropout=GROUNDING_BOX_DROPOUT,
            tasks=GROUNDING_TASKS,
            inventory=GROUNDING_INVENTORY,
            vl_overlay=0.3,
            pick_tail_s=1.0,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            "gs://openpi-assets/checkpoints/pi05_base/params", paligemma_locs=True
        ),
        lr_schedule=_optimizer.CosineDecaySchedule(decay_steps=41_000),
        optimizer=_optimizer.AdamW(lora_lr_scale=10.0 if lora else 1.0),
        stage_loss_weight=0.03,
        target_loss_weight=0.02,
        batch_size=32,
        num_train_steps=41_000,
        holdout_interval=1000,
        fsdp_devices=4,
        num_workers=16,
    )


def get_rena_configs():
    return [
        _rena_grounding("pi05_rena_cotrain_grounding_mv_picktail_v6"),
        _rena_grounding("pi05_rena_cotrain_grounding_mv_picktail_v6_lora", lora=True),
        _rena_grounding("pi05_rena_grounding_ch", repo_ids=(), asset_id="rena_ch"),
        _rena_grounding("pi05_rena_grounding_ch_lora", lora=True, repo_ids=(), asset_id="rena_ch"),
    ]
