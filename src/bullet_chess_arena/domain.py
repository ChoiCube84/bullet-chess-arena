from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

Color = Literal["white", "black"]
Action = int | str


def _finite_non_negative(value: float, field_name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be finite and non-negative")
    return value


@dataclass(frozen=True, slots=True)
class TimeControl:
    initial_seconds: float
    increment_seconds: float = 0.0

    def __post_init__(self) -> None:
        initial = _finite_non_negative(self.initial_seconds, "initial_seconds")
        increment = _finite_non_negative(
            self.increment_seconds, "increment_seconds"
        )
        if initial == 0:
            raise ValueError("initial_seconds must be positive")
        object.__setattr__(self, "initial_seconds", initial)
        object.__setattr__(self, "increment_seconds", increment)

    @property
    def key(self) -> str:
        return f"{self.initial_seconds:g}+{self.increment_seconds:g}"

    def as_dict(self) -> dict[str, float]:
        return {
            "initial_seconds": self.initial_seconds,
            "increment_seconds": self.increment_seconds,
        }


@dataclass(frozen=True, slots=True)
class AgentSpec:
    name: str
    model_id: str
    backend: str
    harness: str
    prompt_hash: str
    provider: str = "local"
    modality: Literal["text", "vision"] = "text"
    tools: tuple[str, ...] = ()
    parameters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for field_name in ("name", "model_id", "backend", "harness", "prompt_hash"):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must not be empty")
        if self.provider != "local":
            raise ValueError("only local/open-weight model providers are supported")

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "model_id": self.model_id,
            "provider": self.provider,
            "backend": self.backend,
            "harness": self.harness,
            "prompt_hash": self.prompt_hash,
            "modality": self.modality,
            "tools": list(self.tools),
            "parameters": dict(self.parameters),
        }


@dataclass(frozen=True, slots=True)
class MatchSpec:
    run_id: str
    game_id: str
    sequence: int
    white: str
    black: str
    time_control: TimeControl
    seed: int
    starting_fen: str
    white_seed: int | None = None
    black_seed: int | None = None
    pair_id: str | None = None
    arena_commit: str | None = None
    environment_commit: str | None = None

    def __post_init__(self) -> None:
        if not self.run_id or not self.game_id:
            raise ValueError("run_id and game_id must not be empty")
        if self.white == self.black:
            raise ValueError("white and black agents must be different")
        if self.sequence < 0:
            raise ValueError("sequence must be non-negative")


@dataclass(frozen=True, slots=True)
class TurnContext:
    observation: Mapping[str, Any]
    info: Mapping[str, Any]
    color: Color
    decision_index: int
    seed: int

    @property
    def own_seconds(self) -> float:
        clocks = self.info["remaining_seconds"]
        return float(clocks[self.color])

    @property
    def legal_actions(self) -> tuple[str, ...]:
        moves = tuple(str(move) for move in self.info["legal_moves_uci"])
        if self.info.get("can_claim_draw"):
            return (*moves, "claim_draw")
        return moves


@dataclass(frozen=True, slots=True)
class AgentDecision:
    action: Action
    raw_output: str = ""
    thought: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
