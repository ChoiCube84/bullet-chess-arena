from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any, Protocol

from bullet_chess_arena.domain import AgentSpec, MatchSpec


class ActionSpace(Protocol):
    @property
    def n(self) -> int: ...


class TimedSelfPlayEnvironment(Protocol):
    action_space: ActionSpace
    unwrapped: Any

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...

    def step_timed(
        self, action: int, elapsed_seconds: float
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]: ...

    def action_for_uci(self, uci: str) -> int: ...

    def close(self) -> None: ...


class EnvironmentFactory(Protocol):
    @property
    def version(self) -> str: ...

    def create(
        self,
        match: MatchSpec,
        white: AgentSpec,
        black: AgentSpec,
    ) -> TimedSelfPlayEnvironment: ...


class GymBulletChessFactory:
    """Construct the renewed integer-action self-play environment."""

    @property
    def version(self) -> str:
        try:
            return version("gym-bullet-chess")
        except PackageNotFoundError:
            return "unknown"

    def create(
        self,
        match: MatchSpec,
        white: AgentSpec,
        black: AgentSpec,
    ) -> TimedSelfPlayEnvironment:
        try:
            from gym_bullet_chess import BulletChessEnv
        except ImportError as exc:
            raise RuntimeError(
                "gym-bullet-chess is not installed; install the sibling repository "
                "with `python -m pip install -e ../gym-bullet-chess`"
            ) from exc

        include_image = "vision" in {white.modality, black.modality}
        return BulletChessEnv(
            initial_seconds=match.time_control.initial_seconds,
            increment_seconds=match.time_control.increment_seconds,
            opponent=None,
            perspective="side_to_move",
            include_board_image=include_image,
        )
