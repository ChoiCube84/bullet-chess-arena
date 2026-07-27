from __future__ import annotations

from typing import Protocol

from bullet_chess_arena.backends.base import (
    GenerationRequest,
    GenerationResponse,
)
from bullet_chess_arena.domain import AgentDecision, TurnContext


class Harness(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def prompt_hash(self) -> str: ...

    def build_request(self, context: TurnContext) -> GenerationRequest: ...

    def parse_response(
        self, response: GenerationResponse, context: TurnContext
    ) -> AgentDecision: ...
