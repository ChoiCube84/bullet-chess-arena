from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from bullet_chess_arena.backends.base import ModelBackend
from bullet_chess_arena.domain import AgentDecision, AgentSpec, TurnContext
from bullet_chess_arena.harnesses.base import Harness


class Agent(Protocol):
    @property
    def spec(self) -> AgentSpec: ...

    def choose_move(self, context: TurnContext) -> AgentDecision: ...

    def close(self) -> None: ...


@dataclass(slots=True)
class HarnessAgent:
    spec: AgentSpec
    backend: ModelBackend
    harness: Harness

    def choose_move(self, context: TurnContext) -> AgentDecision:
        request = self.harness.build_request(context)
        response = self.backend.generate(request)
        return self.harness.parse_response(response, context)

    def close(self) -> None:
        self.backend.close()


@dataclass(slots=True)
class ScriptedAgent:
    """Deterministic test and smoke-test agent."""

    spec: AgentSpec
    actions: list[str]
    _index: int = 0

    def choose_move(self, context: TurnContext) -> AgentDecision:
        if self._index >= len(self.actions):
            raise RuntimeError(f"{self.spec.name} exhausted its scripted actions")
        action = self.actions[self._index]
        self._index += 1
        return AgentDecision(action=action, raw_output=action)

    def close(self) -> None:
        return
