from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import pi0_fast
from openpi.shared import download
from openpi.shared import nnx_utils


def _min_obs_dict(**extra):
    return {
        "image": {"base_0_rgb": np.zeros((1, 224, 224, 3), np.float32)},
        "image_mask": {"base_0_rgb": np.ones((1,), bool)},
        "state": np.zeros((1, 32), np.float32),
        **extra,
    }


def test_task_stage_present():
    obs = _model.Observation.from_dict(_min_obs_dict(task_stage=np.array([1], np.int32)))
    assert obs.task_stage is not None
    assert int(np.asarray(obs.task_stage)[0]) == 1


def test_task_stage_absent_defaults_none():
    obs = _model.Observation.from_dict(_min_obs_dict())
    assert obs.task_stage is None


def test_task_stage_survives_preprocess():
    obs = _model.Observation.from_dict(_min_obs_dict(task_stage=np.array([2], np.int32)))
    out = _model.preprocess_observation(jax.random.key(0), obs, train=False, image_keys=["base_0_rgb"])
    assert out.task_stage is not None
    assert int(np.asarray(out.task_stage)[0]) == 2


def test_the_target_loss_mask_reaches_the_model_beside_the_target_mask():
    masks = {"target_mask": np.array([[True, True, False]]), "target_loss_mask": np.array([[True, False, False]])}
    obs = _model.Observation.from_dict(_min_obs_dict(**masks))
    out = _model.preprocess_observation(jax.random.key(0), obs, train=False, image_keys=["base_0_rgb"])
    assert np.asarray(out.target_mask).tolist() == [[True, True, False]]
    assert np.asarray(out.target_loss_mask).tolist() == [[True, False, False]]


def test_pi0_model():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_sample_actions_and_stage():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()
    model = config.create(key)

    batch_size = 2
    obs = config.fake_obs(batch_size)

    actions, stage_logits = nnx_utils.module_jit(model.sample_actions_and_stage)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)
    assert stage_logits.shape == (batch_size, 3)

    # plain sample_actions is unchanged: still returns only actions
    actions_only = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions_only.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_lora_model():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def test_pi0_fast_model():
    key = jax.random.key(0)
    config = pi0_fast.Pi0FASTConfig()
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size,)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs)
    assert actions.shape == (batch_size, 256)


def test_pi0_fast_lora_model():
    key = jax.random.key(0)
    config = pi0_fast.Pi0FASTConfig(paligemma_variant="gemma_2b_lora")
    model = config.create(key)

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    loss = nnx_utils.module_jit(model.compute_loss)(key, obs, act)
    assert loss.shape == (batch_size,)

    actions = nnx_utils.module_jit(model.sample_actions)(key, obs)
    assert actions.shape == (batch_size, 256)

    lora_filter = nnx_utils.PathRegex(".*lora.*")
    model_state = nnx.state(model)

    lora_state_elems = list(model_state.filter(lora_filter))
    assert len(lora_state_elems) > 0


@pytest.mark.manual
def test_model_restore():
    key = jax.random.key(0)
    config = pi0_config.Pi0Config()

    batch_size = 2
    obs, act = config.fake_obs(batch_size), config.fake_act(batch_size)

    model = config.load(
        _model.restore_params(download.maybe_download("gs://openpi-assets/checkpoints/pi0_base/params"))
    )

    loss = model.compute_loss(key, obs, act)
    assert loss.shape == (batch_size, config.action_horizon)

    actions = model.sample_actions(key, obs, num_steps=10)
    assert actions.shape == (batch_size, model.action_horizon, model.action_dim)


def _dummy_params():
    config = pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy")
    params = nnx.state(config.create(jax.random.key(0))).to_pure_dict()
    return config, jax.tree.map(lambda x: np.asarray(x, jnp.bfloat16), params)


def _real_builds(monkeypatch):
    builds = []
    create = pi0_config.Pi0Config.create

    def counted(self, rng):
        if not isinstance(rng, jax.core.Tracer):
            builds.append(rng)
        return create(self, rng)

    monkeypatch.setattr(pi0_config.Pi0Config, "create", counted)
    return builds


def test_a_checkpoint_with_every_leaf_loads_without_initializing_the_model(monkeypatch):
    config, params = _dummy_params()
    builds = _real_builds(monkeypatch)
    loaded = nnx.state(config.load(params)).to_pure_dict()
    assert builds == []
    jax.tree.map(np.testing.assert_array_equal, loaded, params)


def test_a_leaf_the_checkpoint_lacks_keeps_its_initial_value(monkeypatch):
    config, params = _dummy_params()
    head = params.pop("stage_head_out")
    builds = _real_builds(monkeypatch)
    loaded = nnx.state(config.load(params)).to_pure_dict()
    assert len(builds) == 1
    jax.tree.map(
        lambda x, y: np.testing.assert_array_equal(np.asarray(x, jnp.bfloat16), y), loaded["stage_head_out"], head
    )
    jax.tree.map(np.testing.assert_array_equal, {k: v for k, v in loaded.items() if k != "stage_head_out"}, params)
