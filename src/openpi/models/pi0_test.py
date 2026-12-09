import dataclasses
import re

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from openpi.models import model as _model
from openpi.models.pi0 import LOC0
from openpi.models.pi0 import ki_masks
from openpi.models.pi0 import masked_mean_pool
from openpi.models.pi0 import stage_ce_and_acc
from openpi.models.pi0 import target_ce
import openpi.models.pi0_config as _pi0_config
import openpi.shared.nnx_utils as nnx_utils
import openpi.training.optimizer as _optimizer


def test_masked_mean_pool_ignores_masked():
    tokens = jnp.array([[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]])  # (1, 3, 2)
    mask = jnp.array([[True, True, False]])
    out = masked_mean_pool(tokens, mask)  # -> (1, 2)
    assert jnp.allclose(out, jnp.array([[2.0, 3.0]]))  # mean of first two only


def test_masked_mean_pool_all_masked_is_safe():
    tokens = jnp.ones((1, 2, 2))
    mask = jnp.array([[False, False]])
    out = masked_mean_pool(tokens, mask)
    assert jnp.all(jnp.isfinite(out))  # no NaN from divide-by-zero


def test_stage_ce_perfect_prediction():
    logits = jnp.array([[10.0, -10.0, -10.0], [-10.0, 10.0, -10.0]])
    labels = jnp.array([0, 1], dtype=jnp.int32)
    ce, acc = stage_ce_and_acc(logits, labels)
    assert float(acc) == 1.0
    assert float(ce) < 1e-3


def test_stage_ce_wrong_prediction():
    logits = jnp.array([[-10.0, 10.0, -10.0]])
    labels = jnp.array([0], dtype=jnp.int32)
    ce, acc = stage_ce_and_acc(logits, labels)
    assert float(acc) == 0.0
    assert float(ce) > 1.0


def test_stage_ce_takes_num_stage_classes_from_logits():
    logits = jnp.full((1, 7), -10.0).at[0, 5].set(10.0)
    ce, acc = stage_ce_and_acc(logits, jnp.array([5], dtype=jnp.int32))
    assert float(acc) == 1.0
    assert float(ce) < 1e-3


def test_stage_head_follows_num_stage_classes():
    model = nnx.eval_shape(_pi0_config.Pi0Config(num_stage_classes=7).create, jax.random.key(0))
    assert model.stage_head_out.kernel.value.shape[-1] == 7


def test_load_takes_num_stage_classes_from_checkpoint(monkeypatch):
    monkeypatch.setattr(_model.BaseModelConfig, "load", lambda self, params, **_: self)
    params = {"stage_head_out": {"kernel": np.zeros((4, 7)), "bias": np.zeros(7)}}
    assert _pi0_config.Pi0Config().load(params).num_stage_classes == 7


def test_load_keeps_config_num_stage_classes_without_stage_head(monkeypatch):
    monkeypatch.setattr(_model.BaseModelConfig, "load", lambda self, params, **_: self)
    assert _pi0_config.Pi0Config(num_stage_classes=7).load({}).num_stage_classes == 7


def _get_frozen_state(config: _pi0_config.Pi0Config) -> nnx.State:
    abstract_model = nnx.eval_shape(config.create, jax.random.key(0))

    freeze_filter = config.get_freeze_filter()
    return nnx.state(abstract_model, nnx.All(nnx.Param, freeze_filter)).flat_state()


def test_pi0_full_finetune():
    config = _pi0_config.Pi0Config()
    state = _get_frozen_state(config)
    assert len(state) == 0


def test_pi0_gemma_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora")
    state = _get_frozen_state(config)
    assert len(state) == 9
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    assert all("_1" not in p for p in state)


def test_pi0_gemma_lora32_freezes_only_the_gemma_backbone():
    config = _pi0_config.Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora32")
    state = _get_frozen_state(config)
    assert state
    assert all(p[:2] == ("PaliGemma", "llm") for p in state)
    assert not any("lora" in str(k) or re.search(r"_1$", str(k)) for p in state for k in p)


def test_lora_lr_scale_scales_only_the_lora_updates():
    params = {"q": {"w": jnp.ones(3), "lora_a": jnp.ones(3)}}
    grads = jax.tree.map(lambda x: 0.5 * x, params)
    tx, ref = _optimizer.AdamW(lora_lr_scale=10.0).create(1e-3), _optimizer.AdamW().create(1e-3)
    updates, _ = tx.update(grads, tx.init(params), params)
    want, _ = ref.update(grads, ref.init(params), params)
    np.testing.assert_allclose(updates["q"]["w"], want["q"]["w"])
    np.testing.assert_allclose(updates["q"]["lora_a"], 10 * want["q"]["lora_a"], rtol=1e-6)


def test_pi0_action_expert_lora():
    config = _pi0_config.Pi0Config(action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # excluding embedder, rest of the params should be same as gemma_lora.
    assert len(state) == 8
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)
    # all frozen params should have _1 in their path since it's the action expert.
    assert all(any("_1" in p for p in path) for path in state)


def test_pi0_all_lora():
    config = _pi0_config.Pi0Config(paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    state = _get_frozen_state(config)
    # sum of gemma_lora and action_expert_lora's frozen params.
    assert len(state) == 17
    assert all("lora" not in p for p in state)
    assert all("llm" in p for p in state)


def test_compute_loss_and_stage_gives_flow_loss_and_stage_logits():
    config = _pi0_config.Pi0Config(
        pi05=True, paligemma_variant="dummy", action_expert_variant="dummy", num_stage_classes=7
    )
    model = config.create(jax.random.key(0))
    obs, act = config.fake_obs(2), config.fake_act(2)
    flow, logits = model.compute_loss_and_stage(jax.random.key(1), obs, act, train=True)
    assert flow.shape == (2, config.action_horizon)
    assert logits.shape == (2, 7)


def test_ki_masks_keep_the_prompt_bidirectional_and_the_targets_causal_after_it():
    prefix_mask = jnp.array([[True, True, True, True, False]])
    input_mask, attn = ki_masks(prefix_mask, jnp.zeros(5, bool), jnp.array([[True, True, False]]))
    assert input_mask[0].tolist() == [True, True, True, True, False, True, True, False]
    assert attn[0, :4, :4].all()
    assert not attn[0, :5, 5:].any()
    assert attn[0, 5].tolist() == [True, True, True, True, False, True, False, False]
    assert attn[0, 6].tolist() == [True, True, True, True, False, True, True, False]


@pytest.fixture(scope="module")
def ki():
    config = _pi0_config.Pi0Config(
        pi05=True,
        paligemma_variant="dummy",
        action_expert_variant="dummy",
        language_targets=True,
        max_target_len=6,
        dtype="float32",
    )
    model = config.create(jax.random.key(0))
    # pi0.5's expert starts out ignoring the prefix, so its flow gradient could not reach the backbone either way
    leaves, tree = jax.tree.flatten(nnx.state(model, nnx.Param))
    keys = jax.random.split(jax.random.key(7), len(leaves))
    nnx.update(
        model,
        jax.tree.unflatten(
            tree, [x + 0.02 * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(leaves, keys, strict=True)]
        ),
    )
    rng = np.random.default_rng(0)
    obs = config.fake_obs(2)
    prompt_mask = np.ones((2, config.max_token_len), bool)
    prompt_mask[1, 5:] = False
    obs = dataclasses.replace(
        obs,
        tokenized_prompt=jnp.asarray(rng.integers(0, 1000, (2, config.max_token_len)), jnp.int32),
        tokenized_prompt_mask=jnp.asarray(prompt_mask),
        target_tokens=jnp.asarray(rng.integers(0, 1000, (2, 6)), jnp.int32),
        target_mask=jnp.array([[True] * 6, [True] * 4 + [False] * 2]),
    )
    return config, model, obs


def test_ki_flow_loss_ignores_the_targets_and_trains_only_the_expert(ki):
    config, model, obs = ki
    act = jnp.asarray(np.random.default_rng(1).normal(size=(2, config.action_horizon, config.action_dim)), jnp.float32)
    flow, nll, _, stage_logits = model.compute_target_loss(jax.random.key(1), obs, act)
    ce = target_ce(nll, obs.target_mask)
    other = dataclasses.replace(obs, target_tokens=obs.target_tokens + 7)
    other_flow, other_nll, _, _ = model.compute_target_loss(jax.random.key(1), other, act)
    other_ce = target_ce(other_nll, other.target_mask)
    assert flow.shape == (2, config.action_horizon)
    assert stage_logits.shape == (2, config.num_stage_classes)
    assert jnp.array_equal(flow, other_flow)
    assert ce != other_ce
    np.testing.assert_allclose(flow, model.compute_loss(jax.random.key(1), obs, act), rtol=1e-5, atol=1e-6)

    grads = nnx.grad(lambda m: jnp.mean(m.compute_target_loss(jax.random.key(1), obs, act)[0]))(model)
    flat = {"/".join(map(str, path)): np.abs(np.asarray(g.value)).max() for path, g in grads.flat_state().items()}
    backbone = {p: g for p, g in flat.items() if p.startswith("PaliGemma") and not re.search(r"_1(/|$)", p)}
    expert = {p: g for p, g in flat.items() if re.search(r"_1(/|$)", p)}
    assert backbone
    assert all(g == 0 for g in backbone.values())
    assert any(g > 0 for g in expert.values())
    assert flat["action_in_proj/kernel"] > 0


def test_ki_optimizer_splits_modules_by_the_loss_that_trains_them(ki):
    config, model, obs = ki
    act = jnp.asarray(np.random.default_rng(1).normal(size=(2, config.action_horizon, config.action_dim)), jnp.float32)
    # without the image encoder, whose full-size gradients and optimizer state would not fit a small GPU
    params = nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex("PaliGemma/img/.*")))
    flow_grads = nnx.grad(
        lambda m: jnp.mean(m.compute_target_loss(jax.random.key(1), obs, act)[0]), argnums=nnx.DiffState(0, params)
    )(model)
    ce_grads = nnx.grad(
        lambda m: target_ce(m.compute_target_loss(jax.random.key(1), obs, act)[1], obs.target_mask),
        argnums=nnx.DiffState(0, params),
    )(model)
    labels = _optimizer.module_labels(nnx.state(model, params))
    for grads, module in ((flow_grads, "expert"), (ce_grads, "backbone")):
        trained = jax.tree.map(lambda g: bool(jnp.any(g != 0)), grads)
        for t, label in zip(jax.tree.leaves(trained), jax.tree.leaves(labels), strict=True):
            assert label == module or not t

    params = nnx.state(model, params)
    tx = _optimizer.AdamW(clip_per_module=True).create(1e-3)
    both = jax.tree.map(lambda f, c: f + 1e3 * c, flow_grads, ce_grads)
    expert_only, _ = tx.update(flow_grads, tx.init(params), params)
    mixed, _ = tx.update(both, tx.init(params), params)
    for a, b, label in zip(jax.tree.leaves(expert_only), jax.tree.leaves(mixed), jax.tree.leaves(labels), strict=True):
        if label == "expert":
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-12)


def test_without_insulation_the_flow_loss_trains_the_backbone_too(ki):
    config, model, obs = ki
    act = jnp.asarray(np.random.default_rng(1).normal(size=(2, config.action_horizon, config.action_dim)), jnp.float32)
    model.insulate = False
    try:
        grads = nnx.grad(lambda m: jnp.mean(m.compute_target_loss(jax.random.key(1), obs, act)[0]))(model)
    finally:
        model.insulate = True
    flat = {"/".join(map(str, path)): np.abs(np.asarray(g.value)).max() for path, g in grads.flat_state().items()}
    assert any(g > 0 for p, g in flat.items() if p.startswith("PaliGemma/llm") and not re.search(r"_1(/|$)", p))


def test_stage_loss_counts_only_the_samples_with_actions():
    logits = jnp.array([[5.0, 0.0], [0.0, 5.0]])
    ce, acc = stage_ce_and_acc(logits, jnp.array([0, 0]), jnp.array([True, False]))
    want_ce, want_acc = stage_ce_and_acc(logits[:1], jnp.array([0]))
    assert jnp.allclose(ce, want_ce)
    assert acc == want_acc == 1.0


def test_each_decoded_loc_is_the_one_the_target_loss_finds_likeliest_after_the_ones_before_it(ki):
    _, model, obs = ki
    bins = np.asarray(model.decode_locs(obs))
    assert bins.shape == (2, 4)
    assert ((bins >= 0) & (bins < 1024)).all()
    act = jnp.zeros((2, model.action_horizon, model.action_dim))

    def ce(tokens, upto):
        o = dataclasses.replace(
            obs,
            target_tokens=jnp.asarray(tokens + LOC0, jnp.int32),
            target_mask=jnp.broadcast_to(jnp.arange(4) <= upto, (2, 4)),
        )
        return float(target_ce(model.compute_target_loss(jax.random.key(0), o, act)[1], o.target_mask))

    for i in range(4):
        for other in (0, 511, 1023, 77):
            swapped = bins.copy()
            swapped[:, i] = other
            assert ce(bins, i) <= ce(swapped, i) + 1e-6


def test_decoded_points_are_the_decoded_locs_in_pairs_written_until_the_first_non_loc(ki):
    _, model, obs = ki
    bins, written = (np.asarray(x) for x in model.decode_points(obs, max_points=3))
    assert bins.shape == (2, 3, 2)
    np.testing.assert_array_equal(bins.reshape(2, 6), np.asarray(model.decode_locs(obs, n=6)))
    assert (np.diff(written.astype(int), axis=1) <= 0).all()


def test_decoded_text_starts_with_the_decoded_locs_wherever_the_backbone_prefers_a_loc(ki):
    _, model, obs = ki
    text = np.asarray(model.decode_text(obs, max_tokens=3))
    locs = np.asarray(model.decode_locs(obs, n=3)) + LOC0
    assert text.shape == (2, 3)
    first_is_loc = (text[:, 0] >= LOC0) & (text[:, 0] < LOC0 + 1024)
    np.testing.assert_array_equal(text[first_is_loc, 0], locs[first_is_loc, 0])
    assert (text[~first_is_loc, 0] != locs[~first_is_loc, 0]).all()
