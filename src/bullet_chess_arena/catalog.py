from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tomllib


@dataclass(frozen=True, slots=True)
class ModelPreset:
    name: str
    repository: str
    license: str
    parameters_billions: float
    modality: str
    recommended_gpus: int
    recommended_dtype: str
    engine: str
    source: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.modality not in {"text", "vision"}:
            raise ValueError(f"{self.name}: invalid modality")
        if self.recommended_gpus not in {1, 2}:
            raise ValueError(f"{self.name}: recommended_gpus must be one or two")
        if not self.source.startswith("https://huggingface.co/"):
            raise ValueError(f"{self.name}: source must be an official model card")

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "repository": self.repository,
            "license": self.license,
            "parameters_billions": self.parameters_billions,
            "modality": self.modality,
            "recommended_gpus": self.recommended_gpus,
            "recommended_dtype": self.recommended_dtype,
            "engine": self.engine,
            "source": self.source,
            "notes": self.notes,
        }


def load_catalog(path: str | Path) -> tuple[ModelPreset, ...]:
    with Path(path).open("rb") as handle:
        raw = tomllib.load(handle)
    presets = tuple(
        ModelPreset(
            name=str(item["name"]),
            repository=str(item["repository"]),
            license=str(item["license"]),
            parameters_billions=float(item["parameters_billions"]),
            modality=str(item["modality"]),
            recommended_gpus=int(item["recommended_gpus"]),
            recommended_dtype=str(item["recommended_dtype"]),
            engine=str(item.get("engine", "vllm")),
            source=str(item["source"]),
            notes=str(item.get("notes", "")),
        )
        for item in raw.get("models", ())
    )
    names = [preset.name for preset in presets]
    if len(names) != len(set(names)):
        raise ValueError("catalog model names must be unique")
    return presets
