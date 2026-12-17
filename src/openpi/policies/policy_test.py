from typing import ClassVar

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import action_chunk_broker
import pytest

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.policies import aloha_policy
from openpi.policies import policy_config as _policy_config
from openpi.policies.policy import Policy
from openpi.training import config as _config


class _FakeStageModel(nnx.Module):
    """Minimal nnx.Module exposing both sampling methods for Policy wiring tests."""

    action_horizon = 2
    action_dim = 7

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        b = observation.state.shape[0]
        return jnp.zeros((b, self.action_horizon, self.action_dim))

    def sample_actions_and_stage(self, rng, observation, *, num_steps=10, noise=None):
        b = observation.state.shape[0]
        actions = jnp.zeros((b, self.action_horizon, self.action_dim))
        stage_logits = jnp.broadcast_to(jnp.array([0.0, 5.0, 0.0]), (b, 3))
        return actions, stage_logits


class _FakeActionOnlyModel(nnx.Module):
    """Model without a stage head — Policy must not emit stage_logits."""

    action_horizon = 2
    action_dim = 7

    def sample_actions(self, rng, observation, *, num_steps=10, noise=None):
        b = observation.state.shape[0]
        return jnp.zeros((b, self.action_horizon, self.action_dim))


class _FakeRealtimeModel(_FakeStageModel):
    def sample_actions_realtime_and_stage(
        self, rng, observation, previous_chunk, inference_delay, prefix_attention_horizon, *, num_steps=10, noise=None
    ):
        b = observation.state.shape[0]
        stage_logits = jnp.broadcast_to(jnp.array([0.0, 5.0, 0.0]), (b, 3))
        return previous_chunk * inference_delay + prefix_attention_horizon, stage_logits


def _example():
    # unbatched obs in openpi internal format; Policy.infer adds the batch dim.
    return {
        "image": {"base_0_rgb": np.zeros((224, 224, 3), np.float32)},
        "image_mask": {"base_0_rgb": np.ones((), bool)},
        "state": np.zeros((7,), np.float32),
    }


class _CountingStageModel(_FakeStageModel):
    """Counts reaching the model, so a warm-up can be told from a no-op."""

    calls: ClassVar[int] = 0

    def sample_actions_and_stage(self, rng, observation, *, num_steps=10, noise=None):
        type(self).calls += 1
        return super().sample_actions_and_stage(rng, observation, num_steps=num_steps, noise=noise)


def _batched_observation():
    """`_example()` shaped the way Policy.infer hands it to the model."""
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], _example())
    return _model.Observation.from_dict(inputs)


def test_warm_compiles_sampling_before_any_request_arrives():
    """Sampling must have run once before any request arrives."""
    _CountingStageModel.calls = 0
    policy = Policy(_CountingStageModel())
    assert _CountingStageModel.calls == 0

    policy.warm(_batched_observation())
    assert _CountingStageModel.calls >= 1

    out = policy.infer(_example())
    assert out["actions"].shape == (2, 7)


def test_infer_emits_stage_logits_when_model_supports_it():
    policy = Policy(_FakeStageModel())
    assert policy._returns_stage is True  # noqa: SLF001
    out = policy.infer(_example())
    assert out["actions"].shape == (2, 7)
    assert out["stage_logits"].shape == (3,)
    assert int(np.argmax(out["stage_logits"])) == 1


def test_infer_omits_stage_logits_without_stage_head():
    policy = Policy(_FakeActionOnlyModel())
    assert policy._returns_stage is False  # noqa: SLF001
    out = policy.infer(_example())
    assert out["actions"].shape == (2, 7)
    assert "stage_logits" not in out


@pytest.mark.manual
def test_infer():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    example = aloha_policy.make_aloha_example()
    result = policy.infer(example)

    assert result["actions"].shape == (config.model.action_horizon, 14)


@pytest.mark.manual
def test_broker():
    config = _config.get_config("pi0_aloha_sim")
    policy = _policy_config.create_trained_policy(config, "gs://openpi-assets/checkpoints/pi0_aloha_sim")

    broker = action_chunk_broker.ActionChunkBroker(
        policy,
        # Only execute the first half of the chunk.
        action_horizon=config.model.action_horizon // 2,
    )

    example = aloha_policy.make_aloha_example()
    for _ in range(config.model.action_horizon):
        outputs = broker.infer(example)
        assert outputs["actions"].shape == (14,)


def test_a_request_continuing_a_chunk_samples_it_held_at_its_last_step_to_a_full_chunk():
    rest = np.full((1, 7), 0.5, np.float32)
    out = Policy(_FakeRealtimeModel()).infer({**_example(), "rtc_previous": rest, "rtc_delay": 3})
    np.testing.assert_allclose(out["actions"], np.full((2, 7), 0.5 * 3 + 1))


def test_a_continued_chunk_is_guided_in_the_action_space_the_model_samples():
    mask = _transforms.make_bool_mask(6, -1)
    policy = Policy(
        _FakeRealtimeModel(),
        transforms=[_transforms.DeltaActions(mask)],
        # Unnormalize copies the read-only model output before AbsoluteActions writes into it
        output_transforms=[lambda d: {**d, "actions": np.array(d["actions"])}, _transforms.AbsoluteActions(mask)],
    )
    state, rest, rest_steps, delay = 0.25, 0.5, 1, 3
    example = {**_example(), "state": np.full((7,), state, np.float32)}
    out = policy.infer({**example, "rtc_previous": np.full((rest_steps, 7), rest, np.float32), "rtc_delay": delay})
    guided_joint = (rest - state) * delay + rest_steps + state
    guided_gripper = rest * delay + rest_steps
    np.testing.assert_allclose(out["actions"], np.tile([guided_joint] * 6 + [guided_gripper], (2, 1)))


def test_a_continued_chunk_without_its_delay_is_refused():
    with pytest.raises(ValueError, match="rtc_delay"):
        Policy(_FakeRealtimeModel()).infer({**_example(), "rtc_previous": np.full((1, 7), 0.5, np.float32)})
