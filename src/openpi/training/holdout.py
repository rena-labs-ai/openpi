"""A fixed set of frames from a rena config's holdout (config.rena_split) and how a model does on them: the absolute joint
targets it samples against the commanded ones, through the policy's own input and output transforms. Every model gets
the same frames, the same prompt for each frame (AutolabelPrompt seeded) and the same noise, so their scores compare."""

import collections
from collections.abc import Callable
import dataclasses
import json
import pathlib
from typing import Literal

import jax
import numpy as np

import openpi.policies.rena_policy as rena_policy
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as _transforms


@dataclasses.dataclass
class Holdout:
    batches: list[dict]
    want: np.ndarray  # [n, horizon, 7] the commanded joint targets and gripper
    prompt_kinds: list[Literal["boxes", "text"]]
    datasets: list[str]
    output_transform: _transforms.DataTransformFn

    def predict(self, sample: Callable[[jax.Array, dict], jax.Array], seed: int = 0) -> np.ndarray:
        """Absolute joint targets and gripper [n, horizon, 7] from sample(rng, batch), the normalized model actions
        [b, horizon, dim], each batch with the same rng every time."""
        rngs = jax.random.split(jax.random.key(seed), len(self.batches))
        actions = [a for r, b in zip(rngs, self.batches, strict=True) for a in np.asarray(sample(r, b))]
        states = [s for b in self.batches for s in b["state"]]
        return np.stack(
            [self.output_transform({"state": s, "actions": a})["actions"] for s, a in zip(states, actions, strict=True)]
        )

    def report(self, got: np.ndarray) -> dict:
        kinds, datasets = np.array(self.prompt_kinds), np.array(self.datasets)
        return {
            "all": summary(got, self.want),
            "by_prompt": {k: summary(got[kinds == k], self.want[kinds == k]) for k in sorted(set(self.prompt_kinds))},
            "by_dataset": {
                k: summary(got[datasets == k], self.want[datasets == k])
                for k, _ in collections.Counter(self.datasets).most_common()
            },
        }


GRIPPER_SWITCH_TOLERANCE_STEPS = 5


def first_gripper_switch_step(gripper: np.ndarray) -> np.ndarray:
    closed = gripper > 0.5
    switched = closed != closed[:, :1]
    return np.where(switched.any(1), switched.argmax(1), -1)


def summary(got: np.ndarray, want: np.ndarray) -> dict:
    """got, want [n, horizon, 7]: joints in rad, the gripper in its 0-1 range. A gripper event is a commanded switch
    within the chunk; the model catches it with a switch of its own within GRIPPER_SWITCH_TOLERANCE_STEPS steps."""
    err = np.abs(got - want)
    t_want, t_got = first_gripper_switch_step(want[..., 6]), first_gripper_switch_step(got[..., 6])
    events = t_want >= 0
    caught = events & (t_got >= 0) & (np.abs(t_got - t_want) <= GRIPPER_SWITCH_TOLERANCE_STEPS)
    return {
        "n": len(err),
        "joint_mae": float(err[..., :6].mean()),
        "joint_mae_per_joint": err[..., :6].mean((0, 1)).round(4).tolist(),
        "gripper_mae": float(err[..., 6].mean()),
        "joint_mae_by_step": err[..., :6].mean((0, 2)).round(4).tolist(),
        "gripper_events": int(events.sum()),
        "gripper_event_recall": float(caught.sum() / events.sum()) if events.any() else float("nan"),
        "gripper_false_switch": float((t_got[~events] >= 0).mean()) if (~events).any() else float("nan"),
    }


def load(
    config: _config.TrainConfig, norm_stats: dict, *, batch_size: int, max_frames: int | None = None, seed: int = 0
) -> Holdout | None:
    """Evenly spread frames of the config's holdout, at most max_frames, in whole batches; None when it has fewer
    frames than one batch."""
    data_config = config.data.create(config.assets_dirs, config.model)
    prompts = next((t for t in data_config.repack_transforms.inputs if isinstance(t, rena_policy.RepoPrompts)), None)
    if prompts is None:
        raise ValueError(f"{config.name}: holdout scoring needs a rena data config (RepoPrompts)")
    labels = {repo: pathlib.Path(prompter.labels_path) for repo, prompter in prompts.prompts.items()}
    data_config = dataclasses.replace(
        data_config,
        repo_episodes={
            repo: sorted(_config.rena_split(path, config.data.allow_findings)["holdout"])
            for repo, path in labels.items()
        },
    )
    eval_prompts = rena_policy.RepoPrompts(
        {
            repo: dataclasses.replace(
                prompter, seed=seed, state_dropout=0.0, tasks={}, pick_tail_s=0.0, prompt_mix=None, box_dropout={}
            )
            for repo, prompter in prompts.prompts.items()
        }
    )
    repack = _transforms.compose([eval_prompts if t is prompts else t for t in data_config.repack_transforms.inputs])
    inputs = _transforms.compose(
        [
            *data_config.data_transforms.inputs,
            _transforms.Normalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.model_transforms.inputs,
        ]
    )
    outputs = _transforms.compose(
        [
            *data_config.model_transforms.outputs,
            _transforms.Unnormalize(norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
        ]
    )
    records = {
        repo: {(rec := json.loads(line))["episode_index"]: rec for line in path.read_text().splitlines()}
        for repo, path in labels.items()
    }
    dataset = _data_loader.create_torch_dataset(data_config, config.model.action_horizon, config.model)
    n = len(dataset) if max_frames is None else min(len(dataset), max_frames)
    n -= n % batch_size
    if n == 0:
        return None
    samples, want, kinds, datasets = [], [], [], []
    for i in np.linspace(0, len(dataset) - 1, n).round().astype(int):
        raw = dataset[int(i)]
        # copied before the inputs run: DeltaActions subtracts in place, on memory np.asarray shares with the tensor
        want.append(np.array(raw["action"], dtype=np.float32)[data_config.action_lookback :])
        repo = raw["repo_id"]
        datasets.append(records[repo][int(raw["episode_index"])].get("dataset", repo))
        prompted = repack(dict(raw))
        kinds.append("boxes" if prompted["target_boxes"] else "text")
        samples.append(inputs(prompted))
    batches = [jax.tree.map(lambda *x: np.stack(x), *samples[s : s + batch_size]) for s in range(0, n, batch_size)]
    return Holdout(batches, np.stack(want), kinds, datasets, outputs)
