# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Steered ECSI sampling loop for TDS distance restraints and physical FKS."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
from functools import partial
from typing import TYPE_CHECKING

import torch

from kfold.data.types.model_input import FoldingInput
from kfold.steering.guidance import ParticleGuidance, ParticleWeights, select_particles

if TYPE_CHECKING:
    from kfold.model.modules.ecsi import KFoldECSI

logger = logging.getLogger(__name__)

# Reproduce the evaluated Pocket-only switch on the default 100-step grid.
_POCKET_SDE_END_TIME = 0.014


def _autograd_input(tensor: torch.Tensor) -> torch.Tensor:
    """Detach conditioning and copy tensors created in inference mode."""
    tensor = tensor.detach()
    return tensor.clone() if tensor.is_inference() else tensor


def sample_steered(
    sampler: KFoldECSI,
    f_input: FoldingInput,
    s_inputs: torch.Tensor,
    z: torch.Tensor,
    steering: ParticleGuidance,
    *,
    num_steps: int = 100,
    num_samples: int = 1,
    chunk_size: int | None = None,
    return_traj: bool = False,
) -> dict[str, torch.Tensor]:
    """Run ECSI sampling with stochastic restraint guidance and particle resampling."""
    model = sampler.score_model
    stochastic = sampler.eta > 0
    has_restraints = steering.has_restraints
    needs_grad = has_restraints and stochastic

    # Sample x_T from prior (apo structures)
    x_T = sampler.sample_prior(f_input, num_samples)  # (B, N, Natom, 3)
    x_t = x_T.clone()
    rollout_mask = sampler._prepare_rollout_mask(f_input.atom.pad_mask)
    mask = rollout_mask.mask

    particles = ParticleWeights(steering, x_t)
    guidance_start = steering.config.guidance_start
    short_schedule = num_steps < 3
    sde_end_time = sampler.sde_end_time
    if steering.pocket_only and stochastic and not short_schedule:
        sde_end_time = min(sde_end_time, _POCKET_SDE_END_TIME)

    # Precompute rollout schedule and cache. When restraint autograd is active,
    # build cache tensors outside inference mode so backward can save them.
    cache_ctx = torch.inference_mode(False) if needs_grad else contextlib.nullcontext()
    with cache_ctx, torch.no_grad():
        if needs_grad:
            cache_input = dataclasses.replace(
                f_input,
                atom=dataclasses.replace(
                    f_input.atom,
                    token_index=_autograd_input(f_input.atom.token_index),
                    pad_mask=_autograd_input(f_input.atom.pad_mask),
                ),
                token=dataclasses.replace(
                    f_input.token, pad_mask=_autograd_input(f_input.token.pad_mask)
                ),
            )
            cache_s, cache_z = _autograd_input(s_inputs), _autograd_input(z)
        else:
            cache_input, cache_s, cache_z = f_input, s_inputs, z
        times, churn_steps, fourier_embeds = sampler._prepare_rollout_schedule(
            num_steps, s_inputs.device
        )
        cache = model.build_rollout_cache(cache_input, cache_s, cache_z)
    del z, cache_z

    with torch.no_grad():
        denoise_step = sampler._make_denoise_step(
            cache,
            fourier_embeds[0:1],
            num_samples=num_samples,
            chunk_size=chunk_size,
        )

    def run_step(
        x_t: torch.Tensor, t: float, fourier_step: torch.Tensor, *, guided: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if not guided:
            with torch.no_grad():
                return denoise_step(x_t, x_T, t, fourier_step), None

        with torch.inference_mode(False), torch.no_grad():
            s = model.apply_single_transitions(cache.s_proj, fourier_step)

        estimates, scores = [], []
        batch_size = x_t.shape[1] if chunk_size is None else chunk_size
        with torch.inference_mode(False), torch.enable_grad():
            for particle, prior in zip(
                x_t.split(batch_size, dim=1),
                x_T.split(batch_size, dim=1),
                strict=True,
            ):
                particle = particle.detach().clone().requires_grad_(True)
                prediction = sampler.inference_step(
                    particle,
                    _autograd_input(prior),
                    t,
                    s,
                    cache,
                )
                score = steering.proposal_scores(prediction, particle)
                estimates.append(prediction.detach())
                scores.append(torch.stack(score, dim=-1).detach())
        return torch.cat(estimates, dim=1), torch.cat(scores, dim=1)

    traj: list[torch.Tensor] = []

    def append_traj(x_t: torch.Tensor) -> None:
        if return_traj:
            traj.append(x_t.cpu())

    def resample_history(parents: torch.Tensor) -> None:
        nonlocal x_T
        x_T = select_particles(x_T, parents)
        if traj:
            cpu_parents = parents.cpu()
            traj[:] = [select_particles(frame, cpu_parents) for frame in traj]

    # Sampling loop
    append_traj(x_t)
    for step_idx in range(num_steps):
        # Apply random augmentation without centering to preserve x_T/x_t translation.
        x_t, x_T = sampler.random_augmentation(x_t, x_T, mask=mask, centering=False)

        t_next = times[step_idx + 1]
        x_noisy, t = sampler._apply_resolved_churn(
            x_t,
            x_T,
            rollout_mask.inv_mask_4d,
            times[step_idx],
            churn_steps[step_idx],
        )

        use_ode = t <= sde_end_time
        # A short schedule has no interior step in the usual progress window.
        progress = step_idx / max(num_steps - 1, 1)
        observe = short_schedule or steering.observes_weights(progress)

        # Get denoised prediction \hat{x}_0
        x_0_hat, scores = run_step(
            x_noisy,
            t,
            fourier_embeds[step_idx : step_idx + 1],
            guided=(
                observe
                and has_restraints
                and (short_schedule or progress >= guidance_start)
                and stochastic
                and not use_ode
            ),
        )

        # Rotate x_0_hat toward x_noisy and center without host syncs.
        x_0_hat = sampler._align_and_center(x_0_hat, x_noisy, rollout_mask)

        noise_transform = None
        if observe:
            interval = steering.config.resampling_interval
            if step_idx % interval == 0 and step_idx + 1 < num_steps:
                particles.observe(x_0_hat, progress=progress)
                parents = particles.resample()
                if parents is not None:
                    x_noisy = select_particles(x_noisy, parents)
                    x_0_hat = select_particles(x_0_hat, parents)
                    if scores is not None:
                        scores = select_particles(scores, parents)
                    resample_history(parents)
            if scores is not None:
                noise_transform = partial(particles.twist_noise, scores=scores, mask=mask)

        x_t = sampler._update_step(
            x_noisy,
            x_0_hat,
            x_T,
            mask,
            t,
            t_next,
            mode="ode" if use_ode else "sde",
            equation="si" if use_ode else "ecsi",
            noise_transform=noise_transform,
        )
        append_traj(x_t)

    if has_restraints and not particles.proposal_steps:
        logger.warning("No stochastic ECSI proposal was applied during steering.")
    # Weigh the ECSI endpoint before the slot-specific Contact search.
    particles.observe(x_t)
    parents = particles.resample()
    if parents is not None:
        x_t = select_particles(x_t, parents)
        resample_history(parents)

    correction = steering.terminal_correction
    if correction is not None:
        x_t = correction(x_t, mask)
        if traj:
            traj[-1] = x_t.cpu()

    sample_out: dict[str, torch.Tensor] = {}
    sample_out["init_coordinates"] = x_T
    sample_out["coordinates"] = x_t
    if return_traj:
        sample_out["traj"] = torch.stack(traj, dim=-3)  # (B, N, num_steps, Natom, 3)

    return sample_out
