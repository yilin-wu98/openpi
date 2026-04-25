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

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []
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
        return tokens, input_mask, ar_mask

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

    @override
    def compute_loss(
        self, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions, *, train: bool = False
    ) -> at.Float[at.Array, "*b ah"]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        return jnp.mean(jnp.square(v_t - u_t), axis=-1)

    def _compute_velocity(
            self,
            observation: _model.Observation,
            x_t: _model.Actions,
            time: at.Float[at.Array, " b"],
            prefix_tokens: at.Float[at.Array, "b s emb"],
            prefix_mask: at.Bool[at.Array, "b s"],
            kv_cache: tuple, # Assuming kv_cache type, adjust as needed
        ) -> _model.Actions:
            """Shared method to compute the velocity field v(x, t)."""
            batch_size = x_t.shape[0]
            suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )

            # Attention mask for how suffix attends to suffix
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # Attention mask for how suffix attends to prefix
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # Combined mask for suffix queries attending to [prefix, suffix] keys/values
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)

            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            (_, suffix_out), _ = self.PaliGemma.llm(
                [None, suffix_tokens],
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=[None, adarms_cond],
            )
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
            return v_t

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] =10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        dt = jnp.asarray(dt, dtype=jnp.float32)
        batch_size = observation.state.shape[0]

        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        # Pre-compute KV cache for the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            # RK4 integrator
            v_k1 = self._compute_velocity(observation, x_t, time, prefix_tokens, prefix_mask, kv_cache)
            v_k2 = self._compute_velocity(observation, x_t + dt * v_k1 / 2, time + dt / 2, prefix_tokens, prefix_mask, kv_cache)
            v_k3 = self._compute_velocity(observation, x_t + dt * v_k2 / 2, time + dt / 2, prefix_tokens, prefix_mask, kv_cache)
            v_k4 = self._compute_velocity(observation, x_t + dt * v_k3, time + dt, prefix_tokens, prefix_mask, kv_cache)
            x_next = x_t + dt * (v_k1 + 2 * v_k2 + 2 * v_k3 + v_k4) / 6
            return x_next, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    def sample_actions_parallel(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_samples: int = 8,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        """Sample num_samples action sequences in parallel, reusing the observation KV cache.

        Unlike calling sample_actions N times, this method computes the vision encoder and
        prefix LLM (KV cache) exactly once, then tiles the cached representation to run N
        independent denoising trajectories with different noise. This avoids redundant compute
        on the observation while still producing diverse action samples.

        Args:
            rng: Random key used to draw num_samples independent noise vectors.
            observation: A batch-1 observation. The prefix KV cache is computed once from this.
            num_samples: Number of action samples to draw in parallel.
            num_steps: Number of RK4 integration steps per sample.

        Returns:
            Actions of shape (num_samples, action_horizon, action_dim).
        """
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = -1.0 / num_steps
        dt = jnp.asarray(dt, dtype=jnp.float32)

        # ── Step 1: compute prefix KV cache ONCE for the single observation ──────────
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        # ── Step 2: tile the pre-computed cache to batch=num_samples ─────────────────
        # Observation/token tensors have batch on axis=0; the kv_cache has shape
        # (num_layers, batch, seq_len, num_heads, head_dim) so batch is axis=1.
        def tile(x):
            return jnp.repeat(x, num_samples, axis=0)

        def tile_kv(x):
            return jnp.repeat(x, num_samples, axis=1)

        obs_tiled = jax.tree.map(tile, observation)
        prefix_tokens_tiled = tile(prefix_tokens)
        prefix_mask_tiled = tile(prefix_mask)
        kv_cache_tiled = jax.tree.map(tile_kv, kv_cache)

        # ── Step 3: draw num_samples independent noise vectors ───────────────────────
        noise = jax.random.normal(rng, (num_samples, self.action_horizon, self.action_dim))

        # ── Step 4: denoising loop (RK4) over the tiled batch ────────────────────────
        def step(carry):
            x_t, time = carry
            v_k1 = self._compute_velocity(obs_tiled, x_t, time, prefix_tokens_tiled, prefix_mask_tiled, kv_cache_tiled)
            v_k2 = self._compute_velocity(obs_tiled, x_t + dt * v_k1 / 2, time + dt / 2, prefix_tokens_tiled, prefix_mask_tiled, kv_cache_tiled)
            v_k3 = self._compute_velocity(obs_tiled, x_t + dt * v_k2 / 2, time + dt / 2, prefix_tokens_tiled, prefix_mask_tiled, kv_cache_tiled)
            v_k4 = self._compute_velocity(obs_tiled, x_t + dt * v_k3, time + dt, prefix_tokens_tiled, prefix_mask_tiled, kv_cache_tiled)
            x_next = x_t + dt * (v_k1 + 2 * v_k2 + 2 * v_k3 + v_k4) / 6
            return x_next, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0  # (num_samples, action_horizon, action_dim)

    @override
    def reverse_diffusion(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        clean_actions: _model.Actions,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        """Reverse the flow matching process to get noise from clean actions."""
        observation = _model.preprocess_observation(None, observation, train=False)
        dt = 1.0 / num_steps  # Positive dt for forward integration in time
        dt = jnp.asarray(dt, dtype=jnp.float32)

        # Pre-compute KV cache for the prefix
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def reverse_step(carry):
            x_t, time = carry
            # RK4 integrator using the SAME velocity field
            v_k1 = self._compute_velocity(observation, x_t, time, prefix_tokens, prefix_mask, kv_cache)
            v_k2 = self._compute_velocity(observation, x_t + dt * v_k1 / 2, time + dt / 2, prefix_tokens, prefix_mask, kv_cache)
            v_k3 = self._compute_velocity(observation, x_t + dt * v_k2 / 2, time + dt / 2, prefix_tokens, prefix_mask, kv_cache)
            v_k4 = self._compute_velocity(observation, x_t + dt * v_k3, time + dt, prefix_tokens, prefix_mask, kv_cache)
            x_next = x_t + dt * (v_k1 + 2 * v_k2 + 2 * v_k3 + v_k4) / 6
            return x_next, time + dt

        def cond(carry):
            _, time = carry
            # Integrate from t=0 to t=1
            return time < 1.0 - dt / 2

        # Start from clean_actions at time=0.0 and integrate to time=1.0
        noise, _ = jax.lax.while_loop(cond, reverse_step, (clean_actions, 0.0))
        return noise