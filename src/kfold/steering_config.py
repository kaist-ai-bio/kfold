# Copyright 2026 Korea Advanced Institute of Science and Technology (KAIST)
# SPDX-License-Identifier: Apache-2.0

"""Shared configuration for inference steering."""

from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from sys import float_info

import yaml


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
    """Inference steering settings for restraint guidance and physical potentials."""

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

    def to_dict(self) -> dict:
        """Return a JSON-serializable dictionary of steering configuration values."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SteeringConfig":
        """Parse and validate steering overrides, retaining omitted defaults.

        Parameters
        ----------
        data : dict
            Mapping of steering setting names to override values.

        Returns
        -------
        SteeringConfig
            Validated settings.

        Raises
        ------
        ValueError
            The configuration has invalid fields, types, or values.
        """
        if not isinstance(data, dict) or any(not isinstance(key, str) for key in data):
            raise ValueError("Steering configuration must be a mapping with string keys.")
        if unknown := data.keys() - {field.name for field in fields(cls)}:
            raise ValueError(f"Unknown steering settings: {sorted(unknown)}.")
        if any(value is None for value in data.values()):
            raise ValueError(
                "Omit optional steering settings instead of setting them to null."
            )

        settings = {}
        for key, value in data.items():
            if key not in ("pocket", "contact"):
                settings[key] = value
                continue
            if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
                raise ValueError(f"steering.{key} must be a mapping with string keys.")
            if unknown := value.keys() - {"weight", "gain", "cap"}:
                raise ValueError(f"Unknown steering.{key} settings: {sorted(unknown)}.")
            if any(v is None for v in value.values()):
                raise ValueError(
                    f"Omit optional steering.{key} settings instead of setting null."
                )
            settings[key] = replace(getattr(DEFAULT_STEERING, key), **value)
        return cls(**settings)

    @classmethod
    def load(cls, path: str | Path) -> "SteeringConfig":
        """Load and validate YAML overrides, retaining omitted settings' defaults.

        Parameters
        ----------
        path : str | Path
            YAML file containing steering settings.

        Returns
        -------
        SteeringConfig
            Validated settings.

        Raises
        ------
        ValueError
            The configuration has invalid fields, types, or values.
        """
        path = Path(path)
        if path.suffix not in {".yaml", ".yml"}:
            raise ValueError("Steering configuration must be a YAML file.")
        with path.open() as f:
            overrides = yaml.safe_load(f)
        if overrides is None:
            overrides = {}
        return cls.from_dict(overrides)


DEFAULT_STEERING = SteeringConfig()
