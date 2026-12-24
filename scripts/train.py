import dataclasses
import functools
import logging
import platform
import time
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.models.pi0 as _pi0
import openpi.models.pi0_config as _pi0_config
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.holdout as _holdout
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        acts = observation.action_loss_mask
        if isinstance(config.model, _pi0_config.Pi0Config) and config.model.language_targets:
            chunked_loss, nll, stage_logits = model.compute_target_loss(rng, observation, actions, train=True)
            target_ce = _pi0.target_ce(nll, observation.target_loss_mask)
            aux = {"target_ce": target_ce}
            if acts is not None:
                chunked_loss = chunked_loss * acts[:, None] * (acts.shape[0] / jnp.maximum(jnp.sum(acts), 1))
                aux |= {
                    "target_ce_robot": target_ce_of(nll, observation.target_loss_mask, acts),
                    "target_ce_vl": target_ce_of(nll, observation.target_loss_mask, ~acts),
                }
            flow = jnp.mean(chunked_loss)
            loss = flow + config.target_loss_weight * target_ce
        elif config.stage_loss_weight:
            chunked_loss, stage_logits = model.compute_loss_and_stage(rng, observation, actions, train=True)
            loss = flow = jnp.mean(chunked_loss)
            aux = {}
        else:
            chunked_loss = model.compute_loss(rng, observation, actions, train=True)
            return jnp.mean(chunked_loss), {}
        aux |= {"flow_loss": flow}
        if config.stage_loss_weight:
            ce, acc = _pi0.stage_ce_and_acc(stage_logits, observation.task_stage, acts)
            aux |= {"stage_loss": ce, "stage_acc": acc}
            loss += config.stage_loss_weight * ce
        return loss, aux

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions
    )

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    # Filter out params that aren't kernels.
    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        **(_optimizer.module_norms(grads) if isinstance(config.model, _pi0_config.Pi0Config) else {}),
        "param_norm": optax.global_norm(kernel_params),
        **aux,
    }
    return new_state, info


def target_ce_of(nll: at.Array, target_mask: at.Array, keep: at.Array) -> at.Array:
    """The target cross-entropy of the samples keep [b] keeps; nan when they have no targets, which logging skips."""
    return jnp.where(jnp.any(target_mask & keep[:, None]), _pi0.target_ce(nll, target_mask, keep), jnp.nan)


def holdout_step(state: training_utils.TrainState, rng: at.KeyArrayLike, batch: dict) -> at.Array:
    model = nnx.merge(state.model_def, state.params if state.ema_params is None else state.ema_params)
    model.eval()
    return model.sample_actions(rng, _model.Observation.from_dict(batch), num_steps=10)


def holdout_scores(report: dict) -> dict:
    summary = report["all"]
    scores = {
        f"holdout/{k}": summary[k] for k in ("joint_mae", "gripper_mae", "gripper_event_recall", "gripper_false_switch")
    }
    scores |= {f"holdout/joint_mae_j{j}": v for j, v in enumerate(summary["joint_mae_per_joint"])}
    scores |= {f"holdout/joint_mae_{kind}": s["joint_mae"] for kind, s in report["by_prompt"].items()}
    by_step = wandb.Table(columns=["chunk_step", "joint_mae"], data=list(enumerate(summary["joint_mae_by_step"])))
    scores["holdout/joint_mae_by_step"] = wandb.plot.line(by_step, "chunk_step", "joint_mae")
    return scores


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update("jax_compilation_cache_dir", str(epath.Path("~/.cache/jax").expanduser()))

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=config.keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    # A checkpoint saved at step n trained on batches 0 to n.
    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
        start_batch=checkpoint_manager.latest_step() + 1 if resuming else 0,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    holdout = None
    if config.holdout_interval:
        holdout = _holdout.load(
            config,
            data_loader.data_config().norm_stats,
            batch_size=config.batch_size,
            max_frames=config.holdout_frames,
        )
        if holdout is None:
            logging.warning(f"holdout: fewer frames than one batch of {config.batch_size}, not scored")
        else:
            logging.info(f"holdout: {len(holdout.want)} frames, scored every {config.holdout_interval} steps")

    # Log images from first batch to sanity check, in the canonical IMAGE_KEYS
    # order the model consumes (preprocess_observation re-keys via IMAGE_KEYS
    # before tokenization). Caption labels the panels so dict-insertion order
    # from the data pipeline can't be mistaken for model input order.
    log_keys = [k for k in _model.IMAGE_KEYS if k in batch[0].images]
    batch_size = len(batch[0].images[log_keys[0]])
    caption = " | ".join(log_keys)
    images_to_log = [
        wandb.Image(
            np.concatenate([np.array(batch[0].images[k][i]) for k in log_keys], axis=1),
            caption=caption,
        )
        for i in range(min(5, batch_size))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(
            checkpoint_manager, train_state, data_loader, sharding=train_state_sharding
        )

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )
    pholdout_step = jax.jit(holdout_step, in_shardings=(train_state_sharding, replicated_sharding, data_sharding))
    lr_schedule = config.lr_schedule.create()

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    data_wait, interval_start = 0.0, time.monotonic()
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        infos.append(info)
        if step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.nanmean, stacked_infos))
            now = time.monotonic()
            reduced_info |= {
                "lr": float(lr_schedule(step)),
                "time/step_s": (now - interval_start) / len(infos),
                "time/data_wait_s": data_wait / len(infos),
            }
            data_wait, interval_start = 0.0, now
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {step}: {info_str}")
            wandb.log(reduced_info, step=step)
            infos = []
        if holdout is not None and (step % config.holdout_interval == 0 or step == config.num_train_steps - 1):
            jax.block_until_ready(train_state)
            scoring_start = time.monotonic()
            with sharding.set_mesh(mesh):
                report = holdout.report(holdout.predict(functools.partial(pholdout_step, train_state)))
            summary = report["all"]
            pbar.write(
                f"Step {step}: holdout joint_mae={summary['joint_mae']:.4f}, gripper_mae={summary['gripper_mae']:.4f}"
            )
            wandb.log(holdout_scores(report), step=step)
            interval_start += time.monotonic() - scoring_start
        wait_start = time.monotonic()
        batch = next(data_iter)
        data_wait += time.monotonic() - wait_start

        if (step % config.save_interval == 0 and step > start_step) or step == config.num_train_steps - 1:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, step)

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
