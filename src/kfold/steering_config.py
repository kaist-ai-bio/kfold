# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration for restraint guidance."""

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


DEFAULT_STEERING = SteeringConfig()
