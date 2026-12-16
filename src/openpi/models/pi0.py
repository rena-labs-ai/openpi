import logging

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
import openpi.models.siglip as _siglip
from openpi.shared import array_typing as at

logger = logging.getLogger("openpi")

LOC0 = 256_000  # PaliGemma's <loc0000>; <loc0001> to <loc1023> follow it


def make_attn_mask(input_mask, mask_ar):
    """Adapted from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    return jnp.logical_and(attn_mask, valid_mask)


def target_predictors(out, last_prompt, n_prefix):
    """The outputs [b, t, d] that predict each target token: the prompt's last token for the first target, then each
    target for the next."""
    first = out[jnp.arange(out.shape[0]), last_prompt][:, None]
    return jnp.concatenate([first, out[:, n_prefix:-1]], axis=1)


def target_ce(nll, target_mask, keep=None):
    """Mean cross-entropy of the target tokens target_mask [b, t] marks, over the samples keep [b] keeps (all by
    default); 0 when none is left."""
    w = target_mask if keep is None else target_mask & keep[:, None]
    return jnp.sum(nll * w) / jnp.maximum(jnp.sum(w), 1)


def target_masks(prefix_mask, prefix_ar_mask, target_mask):
    input_mask = jnp.concatenate([prefix_mask, target_mask], axis=1)
    ar_mask = jnp.concatenate([prefix_ar_mask, jnp.ones(target_mask.shape[1], dtype=jnp.bool_)])
    return input_mask, make_attn_mask(input_mask, ar_mask)


@at.typecheck
def posemb_sincos(
    pos: at.Real[at.Array, " b"], embedding_dim: int, min_period: float, max_period: float
) -> at.Float[at.Array, "b {embedding_dim}"]:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if embedding_dim % 2 != 0:
        raise ValueError(f"embedding_dim ({embedding_dim}) must be divisible by 2")

    fraction = jnp.linspace(0.0, 1.0, embedding_dim // 2)
    period = min_period * (max_period / min_period) ** fraction
    sinusoid_input = jnp.einsum(
        "i,j->ij",
        pos,
        1.0 / period * 2 * jnp.pi,
        precision=jax.lax.Precision.HIGHEST,
    )
    return jnp.concatenate([jnp.sin(sinusoid_input), jnp.cos(sinusoid_input)], axis=-1)


def masked_mean_pool(tokens, mask):
    """Mean over the sequence axis, ignoring masked (False) positions.

    tokens: float[b, s, emb]; mask: bool[b, s]. Returns float[b, emb].
    Safe against all-masked rows (divides by a clamped count).
    """
    w = mask.astype(tokens.dtype)[..., None]  # [b, s, 1]
    summed = jnp.sum(tokens * w, axis=1)  # [b, emb]
    count = jnp.clip(jnp.sum(w, axis=1), 1.0)  # [b, 1]
    return summed / count


def stage_ce_and_acc(logits, labels, mask=None):
    """Mean cross-entropy and accuracy of stage logits ``[b, n]`` against int labels ``[b]``, over the samples mask
    ``[b]`` keeps (all by default)."""
    labels = labels.astype(jnp.int32)
    onehot = jax.nn.one_hot(labels, logits.shape[-1])
    logp = jax.nn.log_softmax(logits, axis=-1)
    weight = jnp.ones(labels.shape, jnp.float32) if mask is None else mask.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(weight), 1)
    ce = -jnp.sum(jnp.sum(onehot * logp, axis=-1) * weight) / n
    acc = jnp.sum((jnp.argmax(logits, axis=-1) == labels) * weight) / n
    return ce, acc


def prefix_weights(start: at.Int[at.Array, ""], end: at.Int[at.Array, ""], total: int) -> at.Float[at.Array, " total"]:
    """Real-time chunking's soft mask over a chunk's steps, its exponential schedule: 1 on the first `start` steps,
    falling to 0 at `end`, 0 from there on."""
    start = jnp.minimum(start, end)
    i = jnp.arange(total)
    w = jnp.clip((start - 1 - i) / (end - start + 1) + 1, 0, 1)
    w = w * jnp.expm1(w) / (jnp.e - 1)
    return jnp.where(i >= end, 0.0, w)


class Pi0(_model.BaseModel):
    def __init__(self, config: pi0_config.Pi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)
        # TODO: rewrite gemma in NNX. For now, use bridge.
        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=[paligemma_config, action_expert_config],
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False, True] if config.pi05 else [False, False])
        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)

        # Named outside .*llm.*/.*img.*/.*lora.* so the freeze filter leaves it trainable under LoRA.
        self.stage_head_in = nnx.Linear(paligemma_config.width, action_expert_config.width, rngs=rngs)
        self.stage_head_out = nnx.Linear(action_expert_config.width, config.num_stage_classes, rngs=rngs)

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"], int]:
        input_mask = []
        ar_mask = []
        tokens = []
        n_img_tokens = 0
        # embed images
        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            ar_mask += [False] * image_tokens.shape[1]
            n_img_tokens += image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, n_img_tokens

    @at.typecheck
    def embed_suffix(
        self, obs: _model.Observation, noisy_actions: _model.Actions, timestep: at.Float[at.Array, " b"]
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask, adarms_cond

    def _forward(self, observation, x_t, time):
        """Run one prefix+suffix transformer pass; return outputs needed for loss and stage head."""
        prefix_tokens, prefix_mask, prefix_ar_mask, n_img_tokens = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens],
            mask=attn_mask,
            positions=positions,
            adarms_cond=[None, adarms_cond],
        )
        return prefix_out, prefix_mask, n_img_tokens, suffix_out

    def _flow_inputs(self, rng, observation, actions, *, train):
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        return observation, x_t, u_t, time

    @override
    @at.typecheck
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        observation, x_t, u_t, time = self._flow_inputs(rng, observation, actions, train=train)

        # one big forward pass of prefix + suffix at once
        _prefix_out, _prefix_mask, _n_img_tokens, suffix_out = self._forward(observation, x_t, time)
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    def _stage_logits_from_prefix(self, prefix_out, prefix_mask, n_img_tokens):
        """Stage logits ``[b, num_stage_classes]`` from the pooled image tokens of a prefix pass."""
        img_tokens = prefix_out[:, :n_img_tokens]
        img_mask = prefix_mask[:, :n_img_tokens]
        pooled = masked_mean_pool(img_tokens, img_mask)
        h = nnx.swish(self.stage_head_in(pooled))
        return self.stage_head_out(h)

    def compute_loss_and_stage(self, rng, observation, actions, *, train=False):
        """Like compute_loss, but also returns the stage head's raw logits."""
        observation, x_t, u_t, time = self._flow_inputs(rng, observation, actions, train=train)
        prefix_out, prefix_mask, n_img_tokens, suffix_out = self._forward(observation, x_t, time)
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        flow_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        stage_logits = self._stage_logits_from_prefix(prefix_out, prefix_mask, n_img_tokens)
        return flow_loss, stage_logits

    def _greedy(self, observation: _model.Observation, n: int, *, locs_only: bool) -> tuple[at.Array, at.Array]:
        """n tokens after the prompt, one backbone pass per token over [images | prompt | the tokens so far], each the
        likeliest token (the likeliest <loc> with locs_only): their ids [b, n], and whether the likeliest token over the
        whole vocabulary was a <loc> [b, n]."""
        observation = _model.preprocess_observation(None, observation, train=False)
        prefix_tokens, prefix_mask, prefix_ar_mask, n_img_tokens = self.embed_prefix(observation)
        b, n_prefix = prefix_tokens.shape[:2]
        last_prompt = n_img_tokens + jnp.sum(observation.tokenized_prompt_mask, axis=1) - 1
        tokens = jnp.full((b, n), LOC0, jnp.int32)
        is_loc = jnp.zeros((b, n), jnp.bool_)
        for i in range(n):
            input_mask, attn_mask = target_masks(
                prefix_mask, prefix_ar_mask, jnp.broadcast_to(jnp.arange(n) < i, (b, n))
            )
            targets = self.PaliGemma.llm(tokens, method="embed")
            (out, _), _ = self.PaliGemma.llm(
                [jnp.concatenate([prefix_tokens, targets], axis=1), None],
                mask=attn_mask,
                positions=jnp.cumsum(input_mask, axis=1) - 1,
            )
            logits = self.PaliGemma.llm(target_predictors(out, last_prompt, n_prefix)[:, i : i + 1], method="deembed")
            best = jnp.argmax(logits[:, 0], axis=-1)
            loc = LOC0 + jnp.argmax(logits[:, 0, LOC0 : LOC0 + 1024], axis=-1)
            tokens = tokens.at[:, i].set(loc if locs_only else best)
            is_loc = is_loc.at[:, i].set((best >= LOC0) & (best < LOC0 + 1024))
        return tokens, is_loc

    def decode_text(self, observation: _model.Observation, max_tokens: int = 32) -> at.Int[at.Array, "b n"]:
        """The backbone's greedy answer after the prompt, max_tokens token ids [b, n] to detokenize up to its end."""
        return self._greedy(observation, max_tokens, locs_only=False)[0]

    def decode_locs(self, observation: _model.Observation, n: int = 4) -> at.Int[at.Array, "b n"]:
        """The backbone's greedy pick of n <loc> tokens after the prompt, as bins 0-1023 (y0 x0 y1 x1 for a box)."""
        return self._greedy(observation, n, locs_only=True)[0] - LOC0

    def decode_points(
        self, observation: _model.Observation, max_points: int = 8
    ) -> tuple[at.Int[at.Array, "b p 2"], at.Bool[at.Array, "b p"]]:
        """Up to max_points (y, x) points after the prompt, as RoboPoint's answers are written, decoded greedily until
        the backbone first prefers a token that is not a <loc>: their bins [b, p, 2] and which were written [b, p]."""
        tokens, is_loc = self._greedy(observation, 2 * max_points, locs_only=True)
        bins = tokens - LOC0
        written = jnp.cumprod(is_loc, axis=1).astype(jnp.bool_)
        return bins.reshape(-1, max_points, 2), written.reshape(-1, max_points, 2).all(-1)

    def compute_target_loss(self, rng, observation, actions, *, train=False):
        """The flow loss beside the backbone's cross-entropy on the target tokens, from one backbone pass over
        [images | prompt | targets] and one action expert pass over the images' and prompt's keys and values.

        Returns the flow loss [b, ah], each target token's cross-entropy [b, t] (target_ce averages it), each target
        token's log-partition [b, t] (the z-loss's), and the stage head's logits."""
        observation, x_t, u_t, time = self._flow_inputs(rng, observation, actions, train=train)
        prefix_tokens, prefix_mask, prefix_ar_mask, n_img_tokens = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask, attn_mask = target_masks(prefix_mask, prefix_ar_mask, observation.target_mask)
        targets = self.PaliGemma.llm(observation.target_tokens, method="embed")
        (out, _), kv_cache = self.PaliGemma.llm(
            [jnp.concatenate([prefix_tokens, targets], axis=1), None],
            mask=attn_mask,
            positions=jnp.cumsum(input_mask, axis=1) - 1,
        )

        n_prefix = prefix_tokens.shape[1]
        last_prompt = n_img_tokens + jnp.sum(observation.tokenized_prompt_mask, axis=1) - 1
        logits = self.PaliGemma.llm(target_predictors(out, last_prompt, n_prefix), method="deembed")
        picked = jnp.take_along_axis(logits, observation.target_tokens[..., None], axis=-1)[..., 0]
        log_z = jax.nn.logsumexp(logits, axis=-1)
        nll = log_z - picked

        prefix_kv = jax.tree.map(lambda x: x[:, :, :n_prefix], kv_cache)
        expert_mask = jnp.concatenate(
            [
                einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1]),
                make_attn_mask(suffix_mask, suffix_ar_mask),
            ],
            axis=-1,
        )
        (_, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=expert_mask,
            positions=jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1,
            kv_cache=prefix_kv,
            adarms_cond=[None, adarms_cond],
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        flow = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        return flow, nll, log_z, self._stage_logits_from_prefix(out[:, :n_prefix], prefix_mask, n_img_tokens)

    def _sample_actions_impl(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        num_steps: int | at.Int[at.Array, ""],
        noise: at.Float[at.Array, "b ah ad"] | None,
        guide: tuple[at.Float[at.Array, "b ah ad"], at.Float[at.Array, " ah"], float] | None = None,
    ):
        """Shared denoising loop. Returns (x_0, prefix_out, prefix_mask, n_img_tokens).

        guide, (previous chunk, weights, max guidance weight), steers each step towards the previous chunk where the
        weights are nonzero: real-time chunking's guided inpainting (Black et al. 2025, arXiv:2506.07339).

        prefix_out / n_img_tokens are captured from the prefix forward pass so the
        stage head can pool over image tokens without a second forward pass.
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # first fill KV cache with a forward pass of the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask, n_img_tokens = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        (prefix_out, _), kv_cache = self.PaliGemma.llm(
            [prefix_tokens, None], mask=prefix_attn_mask, positions=positions
        )

        def velocity(x_t, time):
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_tokens.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            assert prefix_out is None
            return self.action_out_proj(suffix_out[:, -self.action_horizon :])

        def step(carry):
            x_t, time = carry
            if guide is None:
                return x_t + dt * velocity(x_t, time), time + dt
            previous, weights, max_guidance_weight = guide

            def denoise(x):
                v = velocity(x, time)
                return x - time * v, v

            x_0_hat, vjp, v_t = jax.vjp(denoise, x_t, has_aux=True)
            correction = vjp((previous - x_0_hat) * weights[None, :, None])[0]
            # the paper's weight, with its time (0 at noise) as 1 - time; the velocity here points towards noise
            inv_r2 = ((1 - time) ** 2 + time**2) / time**2
            c = jnp.nan_to_num(time / (1 - time), posinf=max_guidance_weight)
            v_t = v_t - jnp.minimum(c * inv_r2, max_guidance_weight) * correction
            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0, prefix_out, prefix_mask, n_img_tokens

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        x_0, _, _, _ = self._sample_actions_impl(rng, observation, num_steps, noise)
        return x_0

    def sample_actions_and_stage(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ):
        """Like sample_actions, but also returns the stage head's raw logits."""
        x_0, prefix_out, prefix_mask, n_img_tokens = self._sample_actions_impl(rng, observation, num_steps, noise)
        stage_logits = self._stage_logits_from_prefix(prefix_out, prefix_mask, n_img_tokens)
        return x_0, stage_logits

    def sample_actions_realtime_and_stage(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        previous_chunk: at.Float[at.Array, "b ah ad"],
        inference_delay: at.Int[at.Array, ""],
        prefix_attention_horizon: at.Int[at.Array, ""],
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        max_guidance_weight: float = 5.0,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ):
        """Like sample_actions_and_stage, but a chunk that continues `previous_chunk`, the rest of the chunk playing
        when the observation was taken, aligned to start at this chunk's first step and in the model's action space:
        its first `inference_delay` steps, which play while this inference runs, are kept, and the steps up to
        `prefix_attention_horizon` lean on it less and less."""
        weights = prefix_weights(inference_delay, prefix_attention_horizon, self.action_horizon)
        x_0, prefix_out, prefix_mask, n_img_tokens = self._sample_actions_impl(
            rng, observation, num_steps, noise, guide=(previous_chunk, weights, max_guidance_weight)
        )
        stage_logits = self._stage_logits_from_prefix(prefix_out, prefix_mask, n_img_tokens)
        return x_0, stage_logits
