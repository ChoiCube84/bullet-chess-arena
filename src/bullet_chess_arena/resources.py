from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GpuAllocation:
    devices: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.devices) > 2:
            raise ValueError("a single model may use at most two GPUs")
        if len(set(self.devices)) != len(self.devices):
            raise ValueError("GPU device ids must be unique")
        if any(device < 0 for device in self.devices):
            raise ValueError("GPU device ids must be non-negative")


@dataclass(frozen=True, slots=True)
class ResourcePolicy:
    max_gpus_per_model: int = 2
    require_disjoint_opponents: bool = True

    def __post_init__(self) -> None:
        if not 0 <= self.max_gpus_per_model <= 2:
            raise ValueError("max_gpus_per_model must be between zero and two")

    def validate_pair(
        self, white: GpuAllocation, black: GpuAllocation
    ) -> None:
        for allocation in (white, black):
            if len(allocation.devices) > self.max_gpus_per_model:
                raise ValueError("model allocation exceeds resource policy")
        if self.require_disjoint_opponents and set(white.devices) & set(black.devices):
            raise ValueError("opposing models must use disjoint GPU devices")
