# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Distance restraints and particle weights for TDS-guided ECSI inference."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from kfold.steering.config import DEFAULT_STEERING, GuidanceParameters, SteeringConfig

_DISTANCE_SCALE = 4.0


@dataclass(frozen=True, slots=True)
class DistanceBound:
    """A distance bound between two groups in the reference atom order."""

    left: tuple[int, ...]
    right: tuple[int, ...]
    max_distance: float

    def __post_init__(self) -> None:
        for group in (self.left, self.right):
            if not group or any(type(index) is not int or index < 0 for index in group):
                raise ValueError(
                    "Distance bounds require nonempty groups of atom indices."
                )
            if len(set(group)) != len(group):
                raise ValueError(
                    "Distance-bound atom indices must be unique within each group."
                )
        if set(self.left).intersection(self.right):
            raise ValueError("A distance bound must connect disjoint atom groups.")
        if not math.isfinite(self.max_distance) or not 4 <= self.max_distance <= 20:
            raise ValueError("max_distance must be between 4 and 20 Å.")

    def violation(self, distance: Tensor) -> Tensor:
        return (distance - self.max_distance).clamp_min(0)


@lru_cache(maxsize=128)
def _index_tensor(indices: tuple[int, ...], device: torch.device) -> Tensor:
    return torch.tensor(indices, dtype=torch.long, device=device)


def _distance_energy(
    coords: Tensor, bounds: tuple[DistanceBound, ...], *, pocket: bool
) -> Tensor:
    """Return the squared violations per particle, in squared angstroms."""
    coords = coords.float()
    energy = coords.new_zeros(coords.shape[:-2])
    for bound in bounds:
        left = coords.index_select(-2, _index_tensor(bound.left, coords.device))
        right = coords.index_select(-2, _index_tensor(bound.right, coords.device))
        # Keep the group distance matrix out of the autograd graph.
        with torch.no_grad():
            squared = (
                (left.unsqueeze(-2) - right.unsqueeze(-3)).square().sum(-1).flatten(-2)
            )
            if pocket:
                count = min(8, squared.shape[-1])
                nearest = squared.topk(count, dim=-1, largest=False).indices
            else:
                nearest = squared.argmin(dim=-1, keepdim=True)
        left_index = (nearest // right.shape[-2]).unsqueeze(-1).expand(*nearest.shape, 3)
        right_index = (nearest % right.shape[-2]).unsqueeze(-1).expand(*nearest.shape, 3)
        offset = left.gather(-2, left_index) - right.gather(-2, right_index)
        violations = bound.violation(offset.norm(dim=-1))
        violation = violations[..., 0]
        if pocket:
            # Negative power mean of the closest violations, exactly zero if any
            # pair satisfies the bound. Factoring out the minimum avoids overflow.
            smallest = violation.detach().unsqueeze(-1)
            safe = torch.where(smallest > 0, violations, 1.0)
            ratios = torch.where(smallest > 0, smallest / safe, 1.0)
            violation = smallest.squeeze(-1) * ratios.square().mean(-1).rsqrt()
        energy = energy + 0.5 * violation.square()
    return energy


@dataclass(frozen=True, slots=True)
class ParticleGuidance:
    """Resolved restraints and the inference defaults for the supplied types."""

    pocket_bounds: tuple[DistanceBound, ...] = ()
    contact_bounds: tuple[DistanceBound, ...] = ()
    terminal_correction: Callable[[Tensor, Tensor], Tensor] | None = None
    config: SteeringConfig = DEFAULT_STEERING
    physical_energy: Callable[[Tensor], Tensor] | None = None

    def __post_init__(self) -> None:
        if self.config.physical_enabled != (self.physical_energy is not None):
            raise ValueError("Physical steering settings and energy must agree.")
        if not self.has_restraints and self.physical_energy is None:
            raise ValueError(
                "Particle steering requires a distance restraint or a physical term."
            )

    @property
    def has_restraints(self) -> bool:
        return bool(self.pocket_bounds or self.contact_bounds)

    @property
    def pocket_only(self) -> bool:
        return bool(self.pocket_bounds) and not self.contact_bounds

    def observes_weights(self, progress: float) -> bool:
        end = 0.75 if self.contact_bounds and not self.pocket_bounds else 0.90
        return progress <= end and (
            (self.has_restraints and progress >= self.config.guidance_start)
            or (
                self.physical_energy is not None
                and progress >= self.config.physical_start
            )
        )

    def _pocket_log_reward(self, coords: Tensor) -> Tensor:
        return -self.config.pocket.weight * (
            _distance_energy(coords, self.pocket_bounds, pocket=True) / _DISTANCE_SCALE**2
        )

    def _contact_log_reward(self, coords: Tensor) -> Tensor:
        return -self.config.contact.weight * (
            _distance_energy(coords, self.contact_bounds, pocket=False)
            / _DISTANCE_SCALE**2
        )

    def log_reward(self, coords: Tensor, *, progress: float = 1.0) -> Tensor:
        reward = coords.new_zeros(coords.shape[:-2], dtype=torch.float32)
        if progress >= self.config.guidance_start:
            if self.contact_bounds:
                reward = self._contact_log_reward(coords)
            if self.pocket_bounds:
                reward = reward + self._pocket_log_reward(coords)
        if self.physical_energy is not None and progress >= self.config.physical_start:
            reward = reward - self.config.physical_weight * self.physical_energy(coords)
        return reward

    def proposal_scores(self, prediction: Tensor, noisy: Tensor) -> tuple[Tensor, ...]:
        if self.pocket_only:
            pocket_reward = self._pocket_log_reward(prediction)
            if not pocket_reward.any():
                return (torch.zeros_like(noisy),)
            return torch.autograd.grad(pocket_reward.sum(), noisy)

        contact_reward = self._contact_log_reward(prediction)
        has_contact_grad = bool(contact_reward.any())
        if not self.pocket_bounds:
            if not has_contact_grad:
                return (torch.zeros_like(noisy),)
            return torch.autograd.grad(contact_reward.sum(), noisy)

        pocket_reward = self._pocket_log_reward(prediction)
        has_pocket_grad = bool(pocket_reward.any())
        contact_score = (
            torch.autograd.grad(
                contact_reward.sum(), noisy, retain_graph=has_pocket_grad
            )[0]
            if has_contact_grad
            else torch.zeros_like(noisy)
        )
        pocket_score = (
            torch.autograd.grad(pocket_reward.sum(), noisy)[0]
            if has_pocket_grad
            else torch.zeros_like(noisy)
        )
        return contact_score, pocket_score


def select_particles(value: Tensor, parents: Tensor) -> Tensor:
    """Gather the particle dimension while preserving trailing state dimensions."""
    shape = parents.shape + (1,) * (value.ndim - parents.ndim)
    index = parents.to(value.device).reshape(shape)
    return value.gather(1, index.expand(*parents.shape, *value.shape[2:]))


def _bounded_shift(
    score: Tensor, std: float, mask: Tensor, settings: GuidanceParameters
) -> Tensor:
    shift = (std * settings.gain * score.float()).masked_fill(~mask[..., None], 0.0)
    norm = torch.linalg.vector_norm(shift, dim=(-2, -1), keepdim=True)
    factor = settings.cap / norm.clamp_min(torch.finfo(shift.dtype).tiny)
    return shift * factor.clamp(max=1)


class ParticleWeights:
    """Accumulate incremental bridge and Gaussian density-ratio weights."""

    def __init__(self, guidance: ParticleGuidance, coords: Tensor):
        self.guidance = guidance
        self.can_resample = coords.shape[1] > 1
        self.log_weights = coords.new_zeros(coords.shape[:2], dtype=torch.float32)
        self.previous_reward = torch.zeros_like(self.log_weights)
        self.proposal_steps = 0

    def observe(self, coords: Tensor, *, progress: float = 1.0) -> None:
        if not self.can_resample:
            return
        reward = self.guidance.log_reward(coords, progress=progress)
        self.log_weights += reward - self.previous_reward
        self.previous_reward = reward

    def twist_noise(
        self, noise: Tensor, std: float, scores: Tensor, mask: Tensor
    ) -> Tensor:
        if std <= 0:
            return noise
        settings = self.guidance.config
        if self.guidance.pocket_only:
            shift = _bounded_shift(scores[..., 0], std, mask, settings.pocket)
        else:
            shift = _bounded_shift(scores[..., 0], std, mask, settings.contact)
            if self.guidance.pocket_bounds:
                shift = shift + _bounded_shift(scores[..., 1], std, mask, settings.pocket)
        shift = shift.to(noise.dtype)

        if self.can_resample:
            # The summed shift defines one Gaussian proposal, including
            # cross terms between Pocket and Contact.
            actual_shift = shift.float()
            self.log_weights -= (actual_shift * (noise.float() + 0.5 * actual_shift)).sum(
                (-2, -1)
            )
        self.proposal_steps += 1
        return noise + shift

    def resample(self) -> Tensor | None:
        if not self.can_resample:
            return None
        if not torch.isfinite(self.log_weights).all():
            raise FloatingPointError("Nonfinite particle weights in ECSI steering.")
        rows = self.log_weights.amax(dim=-1) != self.log_weights.amin(dim=-1)
        if not rows.any():
            return None

        count = self.log_weights.shape[-1]
        parents = (
            torch.arange(count, device=self.log_weights.device)
            .expand_as(self.log_weights)
            .clone()
        )
        probabilities = self.log_weights.softmax(dim=-1)
        parents[rows] = torch.multinomial(probabilities[rows], count, replacement=True)
        self.previous_reward = select_particles(self.previous_reward, parents)
        self.log_weights[rows] = 0
        return parents
