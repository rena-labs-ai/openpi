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


@dataclasses.dataclass
class ModelSet:
    """Load several checkpoints from a models.json
    roster: {"models": [{"id", "label", "delivered_at", "task_grammar", "dir"}, ...],
    "default": "<id>"}. An entry may name its own training config ("config"), and with "boxes": true it is also served
    as "<id>+boxes", whose pick and place prompts get the target's box from Gemini once per trial
    (rena_policy.StaticBoxes, gemini_locate), which needs GEMINI_API_KEY set.
    The model is selected per connection (ws path /m/<id>)."""

    # Training config name of every checkpoint in the set whose entry names none.
    config: str
    # Path to the models.json roster.
    roster: str
    # Where each Gemini answer is kept, with the frames it saw.
    boxes_dir: str = "boxes"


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
    policy: Checkpoint | ModelSet | Default = dataclasses.field(default_factory=Default)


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


def anchored(policy: _base_policy.BasePolicy, train_config: _config.TrainConfig) -> _base_policy.BasePolicy:
    if not isinstance(train_config.data, _config.LeRobotRenaDataConfig):
        return policy
    return rena_policy.CommandAnchor(policy)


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
            return anchored(recorded(policy), train_config)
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
    # built on the first boxes entry, so a roster without one needs no GEMINI_API_KEY
    locate = functools.cache(lambda: gemini_locate(pathlib.Path(args.policy.boxes_dir)))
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
        policies[m["id"]] = anchored(policy, train_config)
        catalog[m["id"]] = fields = catalog_fields(m)
        if m.get("boxes"):
            if not isinstance(train_config.data, _config.LeRobotRenaDataConfig):
                raise ValueError(f"{m['id']} asks for boxes, but {train_config.name} draws no boxes")
            policies[f"{m['id']}+boxes"] = rena_policy.StaticBoxes(policies[m["id"]], locate())
            catalog[f"{m['id']}+boxes"] = {**fields, "label": fields["label"] + "+boxes"}
        if roster["default"] in (m["id"], f"{m['id']}+boxes") or train_config.name not in warmed_configs:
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


# A Gemini box smaller than this share of its image is a speck, not the target; a far lego brick is ~0.5%.
MIN_BOX_AREA = 0.002
# Gemini's saved answers are deleted this long after they were written: each trial keeps about 2 MB.
BOXES_KEPT_DAYS = 14
SERVE_PROMPT = pointing.PROMPT.replace(
    "In each image, point to {what}.",
    "In each image, point to {what}. The arm can only reach things on the floor close in front of the robot, so if\n"
    "several things could be {what}, point to the one nearest the robot. Point to the same object in every\n"
    "image that shows it.",
)
assert SERVE_PROMPT != pointing.PROMPT


def box_area(box: list[float]) -> float:
    return (box[2] - box[0]) * (box[3] - box[1])


def ask_frames_by_camera(frames: dict, command: str, what: str) -> tuple[dict, dict]:
    """autolabel_pointing.ask_frames' question, each camera's answer keyed by that camera's name, not by ask_frames'
    image number, which Gemini sometimes counted from 0 and so put every box on the camera before its own."""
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
    schema = {"type": "OBJECT", "properties": dict.fromkeys(keys.values(), view), "required": [*keys.values()]}
    parts = [p for i, c in enumerate(pointing.CAMS) for p in (f"Image {i + 1}: {pointing.NAMES[c]}", frames[c])]
    by_camera = f"\nGive each image's answer under its camera's name: {', '.join(repr(k) for k in keys.values())}."
    gem = pointing.Gemini(pointing.MODEL)
    reply = gem.ask(
        parts,
        SERVE_PROMPT.format(command=command, what=what) + by_camera,
        schema,
        timeout=300,
        config={"thinkingConfig": {"thinkingBudget": 0}},
    )
    answer = {}
    for c, key in keys.items():
        r = reply.get(key) or {}
        p, b = r.get("point") or [], r.get("box_2d") or []
        visible = r.get("visible") and len(p) == 2 and len(b) == 4
        if not visible:
            answer[c] = None
            continue
        (y0, y1), (x0, x1) = sorted((b[0], b[2])), sorted((b[1], b[3]))
        answer[c] = {"point": [p[1] / 1000, p[0] / 1000], "box": [x0 / 1000, y0 / 1000, x1 / 1000, y1 / 1000]}
    return answer, gem.last_usage


def gemini_locate(boxes_dir: pathlib.Path) -> rena_policy.Locate:
    """A StaticBoxes locate: rena-autolabel's deploy question to Gemini on all three cameras, each call kept in
    boxes_dir."""
    # autolabel_pointing.Gemini exits the process without a key; a missing one must stop startup, not the first trial.
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("box variants ask Gemini: set GEMINI_API_KEY")
    boxes_dir.mkdir(parents=True, exist_ok=True)
    expired = time.time() - BOXES_KEPT_DAYS * 86400
    for old in [p for p in boxes_dir.iterdir() if p.is_file() and p.stat().st_mtime < expired]:
        old.unlink()

    def locate(images: dict, command: str, what: str) -> dict:
        t0 = time.monotonic()
        target = re.sub(r"[^\w-]+", "_", what.removeprefix("the "))[:60]
        # microseconds: several clients may ask for the same target within a second
        name = f"{datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}_{target}"
        np.savez_compressed(boxes_dir / f"{name}.npz", **images)
        bgr = {cam: cv2.cvtColor(im, cv2.COLOR_RGB2BGR) for cam, im in images.items()}
        answer, usage = ask_frames_by_camera(bgr, command, what)
        cv2.imwrite(str(boxes_dir / f"{name}.jpg"), pointing.sheet(images, answer))
        record = {
            "command": command,
            "what": what,
            "answer": answer,
            "frames": f"{name}.npz",
            "usage": usage,
            "seconds": time.monotonic() - t0,
        }
        (boxes_dir / f"{name}.json").write_text(json.dumps(record, indent=1))
        boxes = {cam: a and a["box"] for cam, a in answer.items()}
        if specks := {cam: box for cam, box in boxes.items() if box and box_area(box) < MIN_BOX_AREA}:
            logging.info("Dropped Gemini's speck boxes %s", specks)
        return {cam: None if cam in specks else box for cam, box in boxes.items()}

    return locate


def main(args: Args) -> None:
    # A restart's compiles run while robots wait; cached, each is paid once per box.
    jax.config.update("jax_compilation_cache_dir", str(pathlib.Path("~/.cache/jax").expanduser()))
    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating server (host: %s, ip: %s)", hostname, local_ip)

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
