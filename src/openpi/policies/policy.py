from collections.abc import Sequence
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
            self._sample_actions_parallel = None
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)
            # Parallel sampling is an optional capability (currently only Pi0 supports it).
            # We cache a separate jitted fn per num_samples so that num_samples is
            # captured as a Python int in a closure and never passed as a traced arg
            # (jnp.repeat / jax.random.normal require static shapes).
            if hasattr(model, "sample_actions_parallel"):
                self._parallel_model = model
                self._sample_actions_parallel = True  # sentinel: capability exists
                self._parallel_jit_cache: dict[int, Any] = {}
            else:
                self._parallel_model = None
                self._sample_actions_parallel = None

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        # Preserve raw (model-dimension) actions before output transforms slice to env dims.
        actions_raw = outputs.get("actions")
        outputs = self._output_transform(outputs)
        if actions_raw is not None:
            outputs["actions_raw"] = actions_raw
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    def infer_parallel(self, obs: dict, num_samples: int = 8) -> dict:
        """Run inference and return num_samples diverse action sequences.

        The observation embeddings (vision encoder + prefix LLM KV cache) are computed
        only once and shared across all samples. Each sample uses an independent noise
        draw, producing num_samples different action trajectories from the same observation.

        Args:
            obs: Observation dictionary (same format as infer).
            num_samples: Number of action samples to return.

        Returns:
            Dictionary with:
              - "actions": np.ndarray of shape (num_samples, action_horizon, action_dim)
                after output transforms.
              - "actions_raw": same but before output transforms.
              - "state": current robot state.
              - "policy_timing": timing info.
        """
        if self._parallel_model is None:
            raise NotImplementedError(
                f"Model {type(self._model).__name__} does not support parallel action sampling. "
                "Only JAX-based Pi0 models implement sample_actions_parallel."
            )

        # Build (or reuse) a jitted fn with num_samples baked into a closure so it
        # is never passed as a traced JAX argument.  jnp.repeat and jax.random.normal
        # both require static (concrete) shapes, so num_samples must be a Python int
        # known at trace time — not a runtime kwarg.
        if num_samples not in self._parallel_jit_cache:
            import types
            n = num_samples  # concrete Python int captured in closure

            def _sample_n(self_model, rng, observation):
                return type(self._parallel_model).sample_actions_parallel(
                    self_model, rng, observation, num_samples=n
                )

            bound = types.MethodType(_sample_n, self._parallel_model)
            self._parallel_jit_cache[num_samples] = nnx_utils.module_jit(bound)

        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        # Add batch dimension and convert to jax.Array.
        inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        self._rng, sample_rng = jax.random.split(self._rng)

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        # actions: (num_samples, action_horizon, action_dim)
        actions = self._parallel_jit_cache[num_samples](sample_rng, observation)
        model_time = time.monotonic() - start_time

        actions_np = np.asarray(actions)  # (num_samples, ah, ad)
        state_np = np.asarray(inputs["state"][0, ...])  # (state_dim,)

        # Apply output transforms to each sample independently, then re-stack.
        transformed_samples = []
        actions_raw_samples = []
        for i in range(num_samples):
            sample_out = {"state": state_np, "actions": actions_np[i]}
            actions_raw_samples.append(sample_out["actions"])
            sample_out = self._output_transform(sample_out)
            transformed_samples.append(sample_out["actions"])

        outputs = {
            "state": state_np,
            "actions": np.stack(transformed_samples, axis=0),      # (num_samples, ah, ad_out)
            "actions_raw": np.stack(actions_raw_samples, axis=0),  # (num_samples, ah, ad)
            "policy_timing": {"infer_ms": model_time * 1000},
        }
        return outputs

    def reverse_diffusion(self, obs: dict, raw_actions: np.ndarray, *, num_steps: int = 10) -> dict:
        """Reverse the diffusion process to get noise from raw (model-dimension) actions.
        
        Args:
            obs: Observation dictionary containing images, state, and prompt
            clean_actions: Clean action sequence to reverse (shape: [action_horizon, action_dim])
            num_steps: Number of integration steps for the reverse process
            
        Returns:
            Dictionary containing the recovered noise and timing information
        """
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        
        # For reverse diffusion, add the actions directly in the model action space (no padding here).
        # Enforce that callers provide raw model-dimension actions (H, action_dim).
        model_action_dim = int(self._model.action_dim)
        if raw_actions.ndim != 2 or int(raw_actions.shape[-1]) != model_action_dim:
            raise ValueError(
                f"reverse_diffusion expects raw actions of shape (H, {model_action_dim}); got {raw_actions.shape}"
            )
        inputs["actions"] = raw_actions
        
        # Extract actions from inputs (already model-dimension)
        raw_actions = inputs["actions"]
        
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            raw_actions = jnp.asarray(raw_actions)[np.newaxis, ...]  # Add batch dimension
            self._rng, sample_rng = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            raw_actions = torch.from_numpy(raw_actions).to(self._pytorch_device)[None, ...]
            sample_rng = self._pytorch_device
        
        observation = _model.Observation.from_dict(inputs)
        
        # Check if model has reverse_diffusion method
        if hasattr(self._model, 'reverse_diffusion'):
            start_time = time.monotonic()
            noise = self._model.reverse_diffusion(sample_rng, observation, raw_actions, num_steps=num_steps)
            model_time = time.monotonic() - start_time
            
            if self._is_pytorch_model:
                noise = np.asarray(noise[0, ...].detach().cpu())
                raw_actions_out = np.asarray(raw_actions[0, ...].detach().cpu())
            else:
                noise = np.asarray(noise[0, ...])
                raw_actions_out = np.asarray(raw_actions[0, ...])
            
            outputs = {
                "state": inputs["state"],
                "actions": raw_actions_out,  # raw model-dimension actions
                "noise": noise,
            }
            
            # Apply the same output transforms as forward process (including trimming)
            # But preserve the noise since it's not part of the standard forward process outputs
            noise_backup = outputs["noise"]
            actions_raw = outputs.get("actions")
            outputs = self._output_transform(outputs)
            outputs["noise"] = noise_backup  # Restore the noise after transforms
            if actions_raw is not None:
                outputs["actions_raw"] = actions_raw  # Provide raw (padded) actions used for reverse
            
            outputs["policy_timing"] = {
                "reverse_diffusion_ms": model_time * 1000,
            }
            return outputs
        else:
            raise NotImplementedError(f"Model {type(self._model)} does not support reverse diffusion")

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
