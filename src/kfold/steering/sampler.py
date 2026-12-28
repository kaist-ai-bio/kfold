# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Steered ECSI sampling loop for TDS distance restraints and physical FKS."""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch

from kfold.data.types.model_input import FoldingInput
from kfold.steering.guidance import ParticleGuidance, ParticleWeights, select_particles
from kfold.utils.geometry.random_augment import do_centering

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
    align_fn: Callable[..., torch.Tensor],
    num_steps: int = 100,
    num_samples: int = 1,
    chunk_size: int | None = None,
    return_traj: bool = False,
) -> dict[str, torch.Tensor]:
    """Run ECSI sampling with stochastic restraint guidance and particle resampling."""
    model = sampler.score_model
    times = sampler.get_sampling_schedule(num_steps)

    # Sample x_T from prior (apo structures)
    x_T = sampler.sample_prior(f_input, num_samples)  # (B, N, Natom, 3)
    x_t = x_T.clone()
    mask = f_input.atom.pad_mask[..., None, :]  # (B, 1, Natom)
    particles = ParticleWeights(steering, x_t)
    stochastic = sampler.eta > 0
    has_restraints = steering.has_restraints
    guidance_start = steering.config.guidance_start
    short_schedule = num_steps < 3
    sde_end_time = sampler.sde_end_time
    if steering.pocket_only and stochastic and not short_schedule:
        sde_end_time = min(sde_end_time, _POCKET_SDE_END_TIME)

    # Compute time-independent variables
    with torch.no_grad():
        z = model.get_pair_conditioning(f_input, z)
        q, c, p = model.get_atom_embeddings(f_input, z)
        pair_bias = model.get_pair_bias(z)

    grad_input = f_input
    if has_restraints and stochastic:
        with torch.inference_mode(False):
            q, c, p, pair_bias = map(_autograd_input, (q, c, p, pair_bias))
            # The backward pass saves the denoiser indices and masks.
            grad_input = dataclasses.replace(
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

    def run_step(
        x_t: torch.Tensor, t: float, *, guided: bool
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        with torch.no_grad():
            c_noise = torch.tensor(sampler.c_noise(t), device=s_inputs.device)
            s = model.get_single_conditioning(s_inputs, c_noise.view(1, 1))
            if not guided:
                return sampler.inference_step(
                    f_input, x_t, x_T, t, q, c, p, s, pair_bias, chunk_size
                ), None

        estimates, scores = [], []
        with torch.inference_mode(False), torch.enable_grad():
            s = _autograd_input(s)
            batch_size = steering.config.tds_gradient_batch_size
            if chunk_size is not None:
                batch_size = min(batch_size, chunk_size)
            for particle, prior in zip(
                x_t.split(batch_size, dim=1),
                x_T.split(batch_size, dim=1),
                strict=True,
            ):
                particle = particle.detach().clone().requires_grad_(True)
                prediction = sampler.inference_step(
                    grad_input,
                    particle,
                    _autograd_input(prior),
                    t,
                    q,
                    c,
                    p,
                    s,
                    pair_bias,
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

        t = times[step_idx]
        t_next = times[step_idx + 1]

        x_noisy, t = sampler._apply_forward_pinned_churn(x_t, x_T, mask, t)

        use_ode = t <= sde_end_time
        # A short schedule has no interior step in the usual progress window.
        progress = step_idx / max(num_steps - 1, 1)
        observe = short_schedule or steering.observes_weights(progress)

        # Get denoised prediction \hat{x}_0
        x_0_hat, scores = run_step(
            x_noisy,
            t,
            guided=(
                observe
                and has_restraints
                and (short_schedule or progress >= guidance_start)
                and stochastic
                and not use_ode
            ),
        )

        # Rotate x_0_hat toward x_t before centering.
        x_0_hat = align_fn(x_0_hat, x_noisy, mask, rotation_only=True)

        # Centering the predicted x_0_hat
        x_0_hat = do_centering(x_0_hat, mask=mask)

        noise_transform = None
        if observe:
            particles.observe(x_0_hat, progress=progress)
            interval = steering.config.resampling_interval
            if step_idx % interval == 0 and step_idx + 1 < num_steps:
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
