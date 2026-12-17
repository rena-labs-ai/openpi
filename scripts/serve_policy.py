from collections.abc import Callable
import dataclasses
import datetime
import enum
import functools
import json
import logging
import os
import pathlib
import re
import socket
import time
from typing import NamedTuple

import autolabel_pointing as pointing
import cv2
import jax
import numpy as np
from openpi_client import base_policy as _base_policy
import tyro

from openpi.policies import policy as _policy
from openpi.policies import policy_config as _policy_config
from openpi.policies import rena_policy
from openpi.serving import websocket_policy_server
from openpi.training import checkpoints as _checkpoints
from openpi.training import config as _config


class EnvMode(enum.Enum):
    """Supported environments."""

    ALOHA = "aloha"
    ALOHA_SIM = "aloha_sim"
    DROID = "droid"
    LIBERO = "libero"


@dataclasses.dataclass
class Checkpoint:
    """Load a policy from a trained checkpoint."""

    # Training config name (e.g., "pi0_aloha_sim").
    config: str
    # Checkpoint directory (e.g., "checkpoints/pi0_aloha_sim/exp/10000").
    dir: str
    # The client is a simulator, which plays chunks at its own pace: CommandAnchor goes by the arm, not the clock.
    sim: bool = False


@dataclasses.dataclass
class Roster:
    """Serve several rena policies at once, each built from the training config it was trained with, for a client to
    choose by id (see WebsocketPolicyServer). A JSON file:
    {"default": id, "models": [{"id": "<exp>/<step>", "config": "pi05_rena_cotrain_grounding_mv_picktail_v6", "dir": "<checkpoint dir>"}, ...]}
    A model with "boxes": true is also served as "<id>+boxes": its pick and place prompts get the target's box from
    Gemini once per trial (rena_policy.StaticBoxes, gemini_locate), which needs GEMINI_API_KEY set; with "wristboxes":
    true it is also served as "<id>+wristboxes", whose first request of a trial gets the wrist camera's box too, with
    "namelessboxes": true as "<id>+namelessboxes", which is "+wristboxes" with the target's name left out of the prompt
    the model gets ("pick object"), and with "trackedboxes": true as "<id>+trackedboxes", whose later requests get the
    wrist box SAM tracks through the robot's wrist stream (Roster.tracker), and with "box_names": true as
    "<id>+box_names", which is "+boxes" with the target called by the name Gemini gives for what it boxed, in the same
    answer as its boxes (gemini_locate named), and with "tracked_box_names": true as "<id>+tracked_box_names", which is
    "+trackedboxes" with the target named that way."""

    path: str
    # Where each Gemini answer is kept, with the frames it saw.
    boxes_dir: str = "boxes"
    # If set, every request each id answers is recorded in <record_dir>/<id>/ as the model got it, boxes included.
    record_dir: str | None = None
    # host:port of rena-autolabel's track_server, for models with "trackedboxes" or "tracked_box_names", whose client
    # (track_server.TrackerClient) is imported from rena-autolabel's autolabel folder.
    tracker: str | None = None
    # The client is rena-sim: chunks play at the simulator's pace, so CommandAnchor and StaticBoxes go by the arm, not
    # the clock.
    sim: bool = False


@dataclasses.dataclass
class ModelSet:
    """Load several checkpoints of one training config from a models.json
    roster: {"models": [{"id", "label", "delivered_at", "task_grammar", "dir"}, ...],
    "default": "<id>"}; an entry may name its own training config ("config") and ask for box variants as a Roster
    entry does ("boxes": true serves "<id>+boxes", and so on).
    The model is selected per connection (ws path /m/<id>)."""

    # Training config name of every checkpoint in the set whose entry names none.
    config: str
    # Path to the models.json roster.
    roster: str
    # Where each Gemini answer is kept, with the frames it saw.
    boxes_dir: str = "boxes"
    # host:port of rena-autolabel's track_server, for entries with "trackedboxes" or "tracked_box_names", whose client
    # (track_server.TrackerClient) is imported from rena-autolabel's autolabel folder.
    tracker: str | None = None
    # The client is a simulator, which plays chunks at its own pace: CommandAnchor goes by the arm, not the clock.
    sim: bool = False


@dataclasses.dataclass
class Default:
    """Use the default policy for the given environment."""


@dataclasses.dataclass
class Args:
    """Arguments for the serve_policy script."""

    # Environment to serve the policy for. This is only used when serving default policies.
    env: EnvMode = EnvMode.ALOHA_SIM

    # If provided, will be used in case the "prompt" key is not present in the data, or if the model doesn't have a default
    # prompt.
    default_prompt: str | None = None

    # Port to serve the policy on.
    port: int = 8000
    # Record the policy's behavior for debugging.
    record: bool = False

    # Specifies how to load the policy. If not provided, the default policy for the environment will be used.
    policy: Checkpoint | ModelSet | Roster | Default = dataclasses.field(default_factory=Default)


# Default checkpoints that should be used for each environment.
DEFAULT_CHECKPOINT: dict[EnvMode, Checkpoint] = {
    EnvMode.ALOHA: Checkpoint(
        config="pi05_aloha",
        dir="gs://openpi-assets/checkpoints/pi05_base",
    ),
    EnvMode.ALOHA_SIM: Checkpoint(
        config="pi0_aloha_sim",
        dir="gs://openpi-assets/checkpoints/pi0_aloha_sim",
    ),
    EnvMode.DROID: Checkpoint(
        config="pi05_droid",
        dir="gs://openpi-assets/checkpoints/pi05_droid",
    ),
    EnvMode.LIBERO: Checkpoint(
        config="pi05_libero",
        dir="gs://openpi-assets/checkpoints/pi05_libero",
    ),
}


def create_default_policy(env: EnvMode, *, default_prompt: str | None = None) -> _policy.Policy:
    """Create a default policy for the given environment."""
    if checkpoint := DEFAULT_CHECKPOINT.get(env):
        return _policy_config.create_trained_policy(
            _config.get_config(checkpoint.config), checkpoint.dir, default_prompt=default_prompt
        )
    raise ValueError(f"Unsupported environment mode: {env}")


def anchored(
    policy: _base_policy.BasePolicy, train_config: _config.TrainConfig, *, sim: bool
) -> _base_policy.BasePolicy:
    if not (isinstance(train_config.data, _config.LeRobotRenaDataConfig) and train_config.data.anchor == "command"):
        return policy
    return rena_policy.CommandAnchor(policy, sim=sim)


def create_policy(args: Args) -> _base_policy.BasePolicy:
    """Create a policy from the given arguments, recorded as the model gets each request when args.record."""

    def recorded(policy: _policy.Policy) -> _base_policy.BasePolicy:
        return _policy.PolicyRecorder(policy, "policy_records") if args.record else policy

    match args.policy:
        case Checkpoint():
            train_config = _config.get_config(args.policy.config)
            policy = _policy_config.create_trained_policy(
                train_config, args.policy.dir, default_prompt=args.default_prompt
            )
            return anchored(recorded(policy), train_config, sim=args.policy.sim)
        case Default():
            return recorded(create_default_policy(args.env, default_prompt=args.default_prompt))


def checkpoint_norm_stats(ckpt_dir: str) -> dict:
    """Norm stats from the checkpoint's own assets dir. The shared config's
    asset_id names only ONE model's assets, so each sibling checkpoint must
    resolve its own (each self-contained prefix holds exactly one asset id, which may be a path such as
    rena/rena_autolabel_v4_interp)."""
    assets = pathlib.Path(ckpt_dir) / "assets"
    ids = [str(p.parent.relative_to(assets)) for p in assets.rglob("norm_stats.json")]
    if len(ids) != 1:
        raise ValueError(f"expected exactly one asset id under {assets}, got {ids}")
    return _checkpoints.load_norm_stats(assets, ids[0])


def create_model_set(args: Args) -> tuple[dict[str, _base_policy.BasePolicy], str, dict[str, dict]]:
    """(policies, default id, catalog fields per id) from a models.json roster."""
    roster = json.loads(pathlib.Path(args.policy.roster).read_text())
    policies: dict[str, _base_policy.BasePolicy] = {}
    catalog: dict[str, dict] = {}
    variants = box_variants(args.policy.boxes_dir, args.policy.tracker, sim=args.policy.sim)
    warmed_configs: set[str] = set()
    for m in roster["models"]:
        train_config = _config.get_config(m.get("config", args.policy.config))
        logging.info("Loading model %s (%s) from %s", m["id"], train_config.name, m["dir"])
        policy = _policy_config.create_trained_policy(
            train_config,
            m["dir"],
            default_prompt=args.default_prompt,
            norm_stats=checkpoint_norm_stats(m["dir"]),
        )

        def served(mid: str, policy=policy, train_config=train_config) -> _base_policy.BasePolicy:
            return anchored(policy, train_config, sim=args.policy.sim)

        policies[m["id"]] = served(m["id"])
        catalog[m["id"]] = fields = catalog_fields(m)
        boxed = variants(m, served, train_config)
        for vid, variant in boxed.items():
            policies[vid] = variant
            catalog[vid] = {**fields, "label": fields["label"] + vid.removeprefix(m["id"])}
        if roster["default"] in (m["id"], *boxed) or train_config.name not in warmed_configs:
            warm(policy, m["id"], train_config)
            warmed_configs.add(train_config.name)
    return policies, roster["default"], catalog


def catalog_fields(entry: dict) -> dict:
    """What `GET /models` lists beside a roster entry's id; null where the roster has none."""
    return {
        "label": entry.get("label") or entry["id"],
        "delivered_at": entry.get("delivered_at"),
        "task_grammar": entry.get("task_grammar"),
    }


def warm(policy: _policy.Policy, model_id: str, train_config) -> None:
    """Compile a model before the port binds: the default, and the first model of each config, as a config's models
    share one compiled program and a cold one takes about a minute, past a robot's retry timeout.
    Best-effort, since raising here would leave nothing serving at all.
    """
    started = time.monotonic()
    try:
        policy.warm(train_config.model.fake_obs())
    except Exception:
        logging.exception("Warm-up of %s failed; it compiles on first request", model_id)
    else:
        logging.info("Warmed %s in %.0fs", model_id, time.monotonic() - started)


def create_roster(
    roster: Roster, *, default_prompt: str | None = None
) -> tuple[dict[str, _base_policy.BasePolicy], str]:
    """The roster's policies by id, each compiled on client-shaped requests before serving starts, a chunk and one
    continuing a chunk (a first request that compiled would outlast the client's ping timeout), and the default id."""
    doc = json.loads(pathlib.Path(roster.path).read_text())
    policies = {}
    variants = box_variants(roster.boxes_dir, roster.tracker, sim=roster.sim)

    def recorded(policy: _policy.Policy, mid: str) -> _base_policy.BasePolicy:
        return _policy.PolicyRecorder(policy, f"{roster.record_dir}/{mid}") if roster.record_dir else policy

    for m in doc["models"]:
        train_config = _config.get_config(m["config"])
        policy = _policy_config.create_trained_policy(train_config, m["dir"], default_prompt=default_prompt)

        def served(mid: str, policy=policy, train_config=train_config) -> _base_policy.BasePolicy:
            # each id its own anchor: a robot's trial runs on one id
            return anchored(recorded(policy, mid), train_config, sim=roster.sim)

        example = rena_policy.make_rena_example()
        served(m["id"]).infer(example)
        served(m["id"]).infer({**example, _policy.RTC_PREVIOUS: np.zeros((1, 7), np.float32), _policy.RTC_DELAY: 1})
        logging.info("Loaded %s (%s) from %s", m["id"], m["config"], m["dir"])
        policies[m["id"]] = served(m["id"])
        policies.update(variants(m, served, train_config))
    return policies, doc["default"]


class BoxKind(NamedTuple):
    wrist_first: bool = False
    tracked: bool = False
    named: bool = False
    nameless: bool = False


BOX_KINDS = {
    "boxes": BoxKind(),
    "wristboxes": BoxKind(wrist_first=True),
    "namelessboxes": BoxKind(wrist_first=True, nameless=True),
    "trackedboxes": BoxKind(wrist_first=True, tracked=True),
    "box_names": BoxKind(named=True),
    "tracked_box_names": BoxKind(wrist_first=True, tracked=True, named=True),
}


def box_variants(
    boxes_dir: str, tracker: str | None, *, sim: bool
) -> Callable[
    [dict, Callable[[str], _base_policy.BasePolicy], _config.TrainConfig], dict[str, _base_policy.BasePolicy]
]:
    """(entry, served, train_config) -> the entry's box variants by id, "<id>+<kind>" for each BOX_KINDS key it sets,
    each a StaticBoxes over served("<id>+<kind>"). The Gemini locates and the tracker client are made on first use and
    shared by every entry."""
    min_box_area = SIM_MIN_BOX_AREA if sim else MIN_BOX_AREA
    locate = functools.cache(
        lambda named: gemini_locate(pathlib.Path(boxes_dir), min_box_area=min_box_area, named=named)
    )

    @functools.cache
    def client():
        from track_server import TrackerClient

        return TrackerClient(tracker)

    def variants(m, served, train_config):
        out = {}
        for kind, k in BOX_KINDS.items():
            if not m.get(kind):
                continue
            if k.tracked and tracker is None:
                raise ValueError(f"{m['id']} asks for {kind}, but there is no tracker address")
            vid = f"{m['id']}+{kind}"
            out[vid] = rena_policy.StaticBoxes(
                served(vid),
                locate(k.named),
                train_config.data.boxes_in,
                wrist_first=k.wrist_first,
                wrist_tracker=client() if k.tracked else None,
                sim=sim,
                nameless=k.nameless,
                named=k.named,
            )
        return out

    return variants


# A Gemini box smaller than this share of its image is a speck, not the target: a replay got an 8 px wrist box on an
# empty view, and training's labels kept Gemini's noise only where it landed on the object. A far lego brick is ~0.5%.
MIN_BOX_AREA = 0.002
# A simulated lego brick at the start pose fills 0.18-0.19% of a base camera, under MIN_BOX_AREA; this is still 2.5x the
# 8 px speck.
SIM_MIN_BOX_AREA = 0.0005


def box_area(box: list[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def grow_box(box: list[float], area: float = MIN_BOX_AREA) -> list[float]:
    """A box under area grown about its centre to it, its aspect kept, clipped to the image: a drawn outline is a fixed
    width, and round a sim lego brick it left a ~7x5 px hole that hid the brick."""
    if box_area(box) >= area:
        return box
    scale = (area / box_area(box)) ** 0.5
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * scale / 2, (box[3] - box[1]) * scale / 2
    return [max(0.0, cx - hw), max(0.0, cy - hh), min(1.0, cx + hw), min(1.0, cy + hh)]


# Appended to pointing.PROMPT for a named locate; the words of rena-al's name_targets.py, which named the real eval
# targets and, through sim_name_assets.py, the sim's name_box ones.
NAME_ASK = """
Also give "name": the object you pointed to, named in a few words, specific enough to tell it apart from everything
else in the scene: its colour, its kind, and a brand or print if one is visible, for example 'silver Sapporo can' or
'white striped t-shirt'. Never its kind alone, such as 'can': always say at least its colour. Name only that object,
as a noun phrase without an article."""


def ask_frames_named(frames: dict, command: str, what: str) -> tuple[dict, str | None, dict]:
    """autolabel_pointing.ask_frames without thinking, with Gemini's name for what it pointed to in the same answer: its
    answer per camera as ask_frames gives it, the name or None, and the token usage. Each camera's answer comes under
    that camera's name, not ask_frames' image number, which Gemini sometimes counted from 0 and so put every box on the
    camera before its own."""
    keys = {c: pointing.NAMES[c].replace(" ", "_") for c in pointing.CAMS}
    view = {
        "type": "OBJECT",
        "properties": {
            "visible": {"type": "BOOLEAN"},
            "point": {"type": "ARRAY", "items": {"type": "NUMBER"}},
            "box_2d": {"type": "ARRAY", "items": {"type": "NUMBER"}},
        },
        "required": ["visible", "point", "box_2d"],
    }
    schema = {
        "type": "OBJECT",
        "properties": {"name": {"type": "STRING"}, **dict.fromkeys(keys.values(), view)},
        "required": ["name", *keys.values()],
    }
    parts = [p for i, c in enumerate(pointing.CAMS) for p in (f"Image {i + 1}: {pointing.NAMES[c]}", frames[c])]
    by_camera = f"\nGive each image's answer under its camera's name: {', '.join(repr(k) for k in keys.values())}."
    gem = pointing.Gemini(pointing.MODEL)
    reply = gem.ask(
        parts,
        pointing.PROMPT.format(command=command, what=what) + by_camera + NAME_ASK,
        schema,
        timeout=300,
        config={"thinkingConfig": {"thinkingBudget": 0}},
    )
    answer = {}
    for c, key in keys.items():
        r = reply.get(key) or {}
        p, b = r.get("point") or [], r.get("box_2d") or []
        visible = r.get("visible") and len(p) == 2 and len(b) == 4
        answer[c] = (
            {"point": [p[1] / 1000, p[0] / 1000], "box": [b[1] / 1000, b[0] / 1000, b[3] / 1000, b[2] / 1000]}
            if visible
            else None
        )
    return answer, (reply.get("name") or "").strip() or None, gem.last_usage


def gemini_locate(boxes_dir: pathlib.Path, *, min_box_area: float = MIN_BOX_AREA, named: bool = False):
    """A StaticBoxes locate: rena-autolabel's deploy question to Gemini (autolabel_pointing.ask_frames on all three
    cameras, no thinking). Each call is kept in boxes_dir under its own name: the RGB frames Gemini saw (.npz), its
    whole answer before any box is dropped (.json, which names the .npz) and the frames with the boxes drawn (sheet,
    .jpg). A box smaller than min_box_area counts as no box; one smaller than MIN_BOX_AREA is grown to it (grow_box).
    Named, the same question also asks Gemini to name what it boxed (ask_frames_named), and the locate answers the boxes
    and the name."""
    # autolabel_pointing.Gemini exits the process without a key; a missing one must stop startup, not the first trial.
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("box variants ask Gemini: set GEMINI_API_KEY")
    boxes_dir.mkdir(parents=True, exist_ok=True)

    def locate(images: dict, command: str, what: str) -> dict:
        t0 = time.monotonic()
        bgr = {cam: cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for cam, im in images.items()}
        if named:
            answer, name_given, usage = ask_frames_named(bgr, command, what)
        else:
            answer, usage = pointing.ask_frames(bgr, command, what, thinking=False)
        target = re.sub(r"[^\w-]+", "_", what.removeprefix("the "))
        # microseconds: several clients may ask for the same target within a second
        name = f"{datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}_{target}"
        np.savez_compressed(boxes_dir / f"{name}.npz", **images)
        cv2.imwrite(str(boxes_dir / f"{name}.jpg"), pointing.sheet(images, answer))
        record = {
            "command": command,
            "what": what,
            "answer": answer,
            **({"name": name_given} if named else {}),
            "min_box_area": min_box_area,
            "frames": f"{name}.npz",
            "usage": usage,
            "seconds": time.monotonic() - t0,
        }
        (boxes_dir / f"{name}.json").write_text(json.dumps(record, indent=1))
        boxes = {cam: a and a["box"] for cam, a in answer.items()}
        if specks := {cam: box for cam, box in boxes.items() if box and box_area(box) < min_box_area}:
            logging.info("Dropped Gemini's speck boxes %s", specks)
        found = {cam: None if cam in specks or not box else grow_box(box) for cam, box in boxes.items()}
        return (found, name_given) if named else found

    return locate


def main(args: Args) -> None:
    # A restart's compiles run while robots wait; cached, each is paid once per box.
    jax.config.update("jax_compilation_cache_dir", str(pathlib.Path("~/.cache/jax").expanduser()))
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

    if isinstance(args.policy, Roster):
        policies, default = create_roster(args.policy, default_prompt=args.default_prompt)
        server = websocket_policy_server.WebsocketPolicyServer(
            policies=policies, default=default, host="0.0.0.0", port=args.port
        )
        server.serve_forever()
        return

    if isinstance(args.policy, ModelSet):
        policies, default, catalog = create_model_set(args)
        server = websocket_policy_server.WebsocketPolicyServer(
            policies=policies,
            default=default,
            catalog=catalog,
            host="0.0.0.0",
            port=args.port,
        )
        server.serve_forever()
        return

    policy = create_policy(args)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy.metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
