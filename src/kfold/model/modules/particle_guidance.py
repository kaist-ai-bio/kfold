# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Distance restraints and particle weights for TDS-guided ECSI inference."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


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


def _distance_energy(
    coords: Tensor, bounds: tuple[DistanceBound, ...], *, pocket: bool
) -> Tensor:
    """Return the squared violations per particle, in squared angstroms."""
    coords = coords.float()
    energy = coords.new_zeros(coords.shape[:-2])
    for bound in bounds:
        left = coords.index_select(-2, torch.tensor(bound.left, device=coords.device))
        right = coords.index_select(-2, torch.tensor(bound.right, device=coords.device))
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

    def __post_init__(self) -> None:
        if not self.pocket_bounds and not self.contact_bounds:
            raise ValueError("TDS requires at least one distance restraint.")

    @property
    def pocket_only(self) -> bool:
        return not self.contact_bounds

    def first_ode_step(self, num_steps: int) -> int:
        percent = 90 if self.pocket_only else 73
        return (percent * num_steps + 99) // 100

    def observes_weights(self, progress: float) -> bool:
        end = 0.90 if self.pocket_bounds else 0.75
        return 0.10 <= progress <= end

    def _pocket_log_reward(self, coords: Tensor) -> Tensor:
        return -64.0 * (
            _distance_energy(coords, self.pocket_bounds, pocket=True) / 4.0**2
        )

    def _contact_log_reward(self, coords: Tensor) -> Tensor:
        return -16.0 * (
            _distance_energy(coords, self.contact_bounds, pocket=False) / 4.0**2
        )

    def log_reward(self, coords: Tensor) -> Tensor:
        if self.pocket_only:
            return self._pocket_log_reward(coords)
        if not self.pocket_bounds:
            return self._contact_log_reward(coords)
        return self._contact_log_reward(coords) + self._pocket_log_reward(coords)

    def proposal_scores(self, prediction: Tensor, noisy: Tensor) -> tuple[Tensor, ...]:
        if self.pocket_only:
            return torch.autograd.grad(self._pocket_log_reward(prediction).sum(), noisy)
        (contact_score,) = torch.autograd.grad(
            self._contact_log_reward(prediction).sum(),
            noisy,
            retain_graph=bool(self.pocket_bounds),
        )
        if not self.pocket_bounds:
            return (contact_score,)
        (pocket_score,) = torch.autograd.grad(
            self._pocket_log_reward(prediction).sum(), noisy
        )
        return contact_score, pocket_score


def select_particles(value: Tensor, parents: Tensor) -> Tensor:
    """Gather the particle dimension while preserving trailing state dimensions."""
    shape = parents.shape + (1,) * (value.ndim - parents.ndim)
    index = parents.to(value.device).reshape(shape)
    return value.gather(1, index.expand(*parents.shape, *value.shape[2:]))


def _bounded_shift(
    score: Tensor, std: float, mask: Tensor, gain: float, cap: float
) -> Tensor:
    shift = (std * gain * score.float()).masked_fill(~mask[..., None], 0.0)
    norm = torch.linalg.vector_norm(shift, dim=(-2, -1), keepdim=True)
    factor = cap / norm.clamp_min(torch.finfo(shift.dtype).tiny)
    return shift * factor.clamp(max=1)


class ParticleWeights:
    """Accumulate incremental bridge and Gaussian density-ratio weights."""

    def __init__(self, guidance: ParticleGuidance, coords: Tensor):
        self.guidance = guidance
        self.log_weights = coords.new_zeros(coords.shape[:2], dtype=torch.float32)
        self.previous_reward = torch.zeros_like(self.log_weights)
        self.proposal_steps = 0

    def observe(self, coords: Tensor) -> None:
        reward = self.guidance.log_reward(coords)
        self.log_weights += reward - self.previous_reward
        self.previous_reward = reward

    def twist_noise(
        self, noise: Tensor, std: float, scores: Tensor, mask: Tensor
    ) -> Tensor:
        if std <= 0:
            return noise
        if self.guidance.pocket_only:
            shift = _bounded_shift(scores[..., 0], std, mask, gain=1.0, cap=4.0)
        else:
            shift = _bounded_shift(scores[..., 0], std, mask, gain=2.0, cap=8.0)
            if self.guidance.pocket_bounds:
                shift = shift + _bounded_shift(
                    scores[..., 1], std, mask, gain=1.0, cap=4.0
                )
        shift = shift.to(noise.dtype)

        # The actual summed shift defines one Gaussian proposal. Evaluate log K/Q
        # on that shift after each term's cap, including joint cross terms.
        actual_shift = shift.float()
        self.log_weights -= (actual_shift * (noise.float() + 0.5 * actual_shift)).sum(
            (-2, -1)
        )
        self.proposal_steps += 1
        return noise + shift

    def resample(self) -> Tensor | None:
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
