from collections.abc import Sequence
import concurrent.futures
import datetime
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy

# A request that continues the chunk its client is playing (real-time chunking, Pi0.sample_actions_realtime_and_stage):
# the rest of that chunk from the step after the observation, as the actions a reply carries, and the steps the client
# expects to pass before this reply lands.
RTC_PREVIOUS = "rtc_previous"
RTC_DELAY = "rtc_delay"


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
            self._returns_stage = False
        else:
            # JAX model setup
            if hasattr(model, "sample_actions_and_stage"):
                self._sample_actions = nnx_utils.module_jit(model.sample_actions_and_stage)
                self._returns_stage = True
            else:
                self._sample_actions = nnx_utils.module_jit(model.sample_actions)
                self._returns_stage = False
            if hasattr(model, "sample_actions_realtime_and_stage"):
                self._sample_realtime = nnx_utils.module_jit(model.sample_actions_realtime_and_stage)
            self._rng = rng or jax.random.key(0)

    def warm(self, observation: _model.Observation) -> None:
        """Compile sample_actions now rather than inside the first request.

        The observation must already be post-transform (a model config's
        ``fake_obs()``): the jit cache keys on those shapes, not a raw schema.
        """
        if self._is_pytorch_model:
            return
        self._rng, sample_rng = jax.random.split(self._rng)
        jax.block_until_ready(self._sample_actions(sample_rng, observation, **self._sample_kwargs))
        if hasattr(self, "_sample_realtime"):
            previous = jnp.zeros((observation.state.shape[0], self._model.action_horizon, self._model.action_dim))
            jax.block_until_ready(
                self._sample_realtime(
                    sample_rng, observation, previous, jnp.int32(1), jnp.int32(1), **self._sample_kwargs
                )
            )

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        t0 = time.monotonic()

        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        playing, delay = inputs.pop(RTC_PREVIOUS, None), inputs.pop(RTC_DELAY, None)
        if playing is not None and (delay is None or not hasattr(self, "_sample_realtime")):
            raise ValueError(f"a request continuing a chunk needs {RTC_DELAY} and a model that samples one")
        if playing is not None:
            # the rest of the chunk playing, in the request's action space; held at its last step to a full chunk
            rest = np.asarray(playing, dtype=np.float32)[: self._model.action_horizon]
            held = np.repeat(rest[-1:], self._model.action_horizon - len(rest), axis=0)
            inputs["actions"] = np.concatenate([rest, held])
        inputs = self._input_transform(inputs)
        if playing is not None:
            previous = inputs.pop("actions")
            inputs.pop("action_loss_mask", None)
            inputs.pop("stage_loss_mask", None)
        t1 = time.monotonic()

        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device
        t2 = time.monotonic()

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        t3 = time.monotonic()

        if playing is not None:
            actions, stage_logits = self._sample_realtime(
                sample_rng_or_pytorch_device,
                observation,
                jnp.asarray(previous)[None],
                jnp.int32(delay),
                jnp.int32(len(rest)),
                **sample_kwargs,
            )
            outputs = {"state": inputs["state"], "actions": actions, "stage_logits": stage_logits}
        elif self._returns_stage:
            actions, stage_logits = self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs)
            outputs = {
                "state": inputs["state"],
                "actions": actions,
                "stage_logits": stage_logits,
            }
        else:
            outputs = {
                "state": inputs["state"],
                "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
            }
        t4 = time.monotonic()

        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
        t5 = time.monotonic()

        outputs = self._output_transform(outputs)
        t6 = time.monotonic()

        outputs["policy_timing"] = {
            "input_transform_ms": (t1 - t0) * 1000,
            "to_device_ms": (t2 - t1) * 1000,
            "build_obs_ms": (t3 - t2) * 1000,
            "sample_actions_ms": (t4 - t3) * 1000,
            "to_numpy_ms": (t5 - t4) * 1000,
            "output_transform_ms": (t6 - t5) * 1000,
            "policy_total_ms": (t6 - t0) * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records each request the policy answers, with its reply and the time, to its own compressed file in record_dir,
    <YYYYmmdd_HHMMSS_microseconds>.npz, so a restarted server adds to a record rather than overwriting it. Files are
    written off the inference path, one at a time."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._writer = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="record")

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = flax.traverse_util.flatten_dict({"inputs": obs, "outputs": results, "time": time.time()}, sep="/")
        data = {key: np.asarray(value) for key, value in data.items()}
        output_path = self._record_dir / f"{datetime.datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f')}.npz"

        self._writer.submit(np.savez_compressed, output_path, **data)
        return results

    @property
    def metadata(self) -> dict[str, Any]:
        return self._policy.metadata
