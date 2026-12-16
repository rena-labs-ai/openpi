import dataclasses

import jax
import numpy as np

from openpi import transforms as _transforms
import openpi.models.pi0_config as _pi0_config
from openpi.policies import rena_policy
from openpi.shared import normalize as _normalize

MASK = _transforms.make_bool_mask(6, -1)


def test_command_anchor_makes_joint_actions_relative_to_the_last_command_and_back():
    state = np.array([0.0, -1.0, 1.0, 0.5, 0.0, 0.0, 0.3], np.float32)
    prev = np.array([0.1, -0.9, 1.1, 0.6, 0.1, 0.1, 0.9], np.float32)
    chunk = np.stack([prev, prev + 0.2, prev + 0.4]).astype(np.float32)
    data = rena_policy.AnchorOnCommand()(
        {"observation.state": state, "observation.prev_action": prev, "actions": chunk[1:]}
    )
    np.testing.assert_allclose(data["observation.state"], [0.1, -0.9, 1.1, 0.6, 0.1, 0.1, 0.3])
    rel = _transforms.DeltaActions(MASK)({"state": data["observation.state"], "actions": np.array(data["actions"])})
    np.testing.assert_allclose(rel["actions"][:, :6], [[0.2] * 6, [0.4] * 6], atol=1e-6)
    np.testing.assert_allclose(rel["actions"][:, 6], [1.1, 1.3], atol=1e-6)
    back = _transforms.AbsoluteActions(MASK)(rel)
    np.testing.assert_allclose(back["actions"], chunk[1:], atol=1e-6)


def test_per_timestep_stats_map_each_steps_quantiles_to_minus_one_and_one_and_round_trip():
    q01 = np.stack([np.full(7, -0.1 * (k + 1)) for k in range(3)])
    q99 = -q01
    stats = {"actions": _normalize.NormStats(mean=np.zeros((3, 7)), std=np.ones((3, 7)), q01=q01, q99=q99)}
    normed = _transforms.Normalize(stats, use_quantiles=True)({"actions": q99.copy()})["actions"]
    np.testing.assert_allclose(normed, np.ones((3, 7)), atol=1e-4)
    padded = np.concatenate([normed, np.full((3, 25), 7.0)], axis=-1)
    back = _transforms.Unnormalize(stats, use_quantiles=True)({"actions": padded})["actions"]
    np.testing.assert_allclose(back[:, :7], q99, atol=1e-4)
    np.testing.assert_allclose(back[:, 7:], 7.0)


def test_a_masked_out_grounded_image_changes_no_flow_loss():
    config = _pi0_config.Pi0Config(pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", dtype="float32")
    model = config.create(jax.random.key(0))
    obs, act = config.fake_obs(2), config.fake_act(2)
    masked = dataclasses.replace(obs, image_masks={**obs.image_masks, "grounded_rgb": np.zeros(2, bool)})
    other = dataclasses.replace(
        masked, images={**masked.images, "grounded_rgb": np.ones_like(masked.images["grounded_rgb"])}
    )
    np.testing.assert_array_equal(
        model.compute_loss(jax.random.key(1), masked, act), model.compute_loss(jax.random.key(1), other, act)
    )
