# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration for inference steering."""

from dataclasses import dataclass, fields
from sys import float_info


@dataclass(frozen=True, slots=True, kw_only=True)
class GuidanceParameters:
    weight: float
    gain: float
    cap: float

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) not in (int, float) or not 0 <= value <= float_info.max:
                raise ValueError(f"{field.name} must be a finite non-negative number.")


@dataclass(frozen=True, slots=True, kw_only=True)
class SteeringConfig:
    pocket: GuidanceParameters = GuidanceParameters(weight=64.0, gain=1.0, cap=4.0)
    contact: GuidanceParameters = GuidanceParameters(weight=16.0, gain=2.0, cap=8.0)
    use_potentials: bool = False
    physical_weight: float = 0.08
    physical_start: float = 0.40
    guidance_start: float = 0.10
    resampling_interval: int = 3
    tds_gradient_batch_size: int = 1
    max_parallel_samples: int = 10

    def __post_init__(self) -> None:
        if type(self.use_potentials) is not bool:
            raise ValueError("steering.use_potentials must be a boolean.")
        for key in ("physical_start", "guidance_start"):
            value = getattr(self, key)
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"steering.{key} must be between 0 and 1.")
        for key in (
            "resampling_interval",
            "tds_gradient_batch_size",
            "max_parallel_samples",
        ):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"steering.{key} must be a positive integer.")
        weight = self.physical_weight
        if type(weight) not in (int, float) or not 0 <= weight <= float_info.max:
            raise ValueError(
                "steering.physical_weight must be a finite non-negative number."
            )

    @property
    def physical_enabled(self) -> bool:
        return self.use_potentials and self.physical_weight > 0


DEFAULT_STEERING = SteeringConfig()
