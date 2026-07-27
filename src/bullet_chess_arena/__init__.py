"""Research arena for time-aware language agents."""

from bullet_chess_arena.domain import (
    AgentDecision,
    AgentSpec,
    MatchSpec,
    TimeControl,
    TurnContext,
)
from bullet_chess_arena.match import MatchRunner

__all__ = [
    "AgentDecision",
    "AgentSpec",
    "MatchRunner",
    "MatchSpec",
    "TimeControl",
    "TurnContext",
]

__version__ = "0.1.0"
