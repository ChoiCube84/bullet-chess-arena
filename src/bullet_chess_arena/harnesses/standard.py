from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Any

from bullet_chess_arena.backends.base import (
    GenerationRequest,
    GenerationResponse,
    Message,
)
from bullet_chess_arena.domain import AgentDecision, TurnContext

_ACTION_LINE = re.compile(
    r"(?im)^\s*Action\s*:\s*([a-h][1-8][a-h][1-8][qrbn]?|claim_draw)\s*$"
)
_THOUGHT_LINE = re.compile(r"(?im)^\s*Thought\s*:\s*(.+?)\s*$")


def _hash_payload(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _position_text(context: TurnContext) -> str:
    info = context.info
    clocks = info["remaining_seconds"]
    legal = " ".join(context.legal_actions)
    return "\n".join(
        (
            f"FEN: {info['fen']}",
            f"Turn: {info['turn']}",
            f"White clock: {float(clocks['white']):.3f}s",
            f"Black clock: {float(clocks['black']):.3f}s",
            f"Can claim draw: {'yes' if info.get('can_claim_draw') else 'no'}",
            f"Legal actions: {legal}",
        )
    )


def _parse(
    response: GenerationResponse,
    context: TurnContext,
    *,
    require_thought: bool,
    harness_name: str,
) -> AgentDecision:
    text = response.text.strip()
    action_match = _ACTION_LINE.search(text)
    thought_match = _THOUGHT_LINE.search(text)
    action = action_match.group(1).lower() if action_match else ""
    thought = thought_match.group(1).strip() if thought_match else None

    errors: list[str] = []
    if not action:
        errors.append("missing_action_line")
    elif action not in context.legal_actions:
        errors.append("action_not_legal")
    if require_thought and not thought:
        errors.append("missing_thought_line")

    return AgentDecision(
        action=action,
        raw_output=response.text,
        thought=thought,
        metadata={
            "harness": harness_name,
            "parse_valid": not errors,
            "parse_errors": errors,
            "finish_reason": response.finish_reason,
            "usage": dict(response.usage),
            "backend": dict(response.metadata),
        },
    )


@dataclass(frozen=True, slots=True)
class ReActHarness:
    max_tokens: int = 96
    temperature: float = 0.0
    max_thought_words: int = 32

    @property
    def name(self) -> str:
        return "react"

    @property
    def prompt_hash(self) -> str:
        return _hash_payload(
            {
                "name": self.name,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "max_thought_words": self.max_thought_words,
                "template_version": 1,
            }
        )

    def build_request(self, context: TurnContext) -> GenerationRequest:
        system = (
            "You are playing timed chess without access to a chess engine. "
            "All reasoning consumes your clock. Select one action from the legal "
            "action list. Output exactly two lines:\n"
            f"Thought: <at most {self.max_thought_words} words>\n"
            "Action: <UCI or claim_draw>\n"
            "Do not use markdown or add other text."
        )
        return GenerationRequest(
            messages=(
                Message(role="system", content=system),
                Message(role="user", content=_position_text(context)),
            ),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=(),
            seed=context.seed,
            metadata={"harness": self.name},
        )

    def parse_response(
        self, response: GenerationResponse, context: TurnContext
    ) -> AgentDecision:
        return _parse(
            response,
            context,
            require_thought=True,
            harness_name=self.name,
        )


@dataclass(frozen=True, slots=True)
class ReflexHarness:
    max_tokens: int = 16
    temperature: float = 0.0

    @property
    def name(self) -> str:
        return "reflex"

    @property
    def prompt_hash(self) -> str:
        return _hash_payload(
            {
                "name": self.name,
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "template_version": 1,
            }
        )

    def build_request(self, context: TurnContext) -> GenerationRequest:
        system = (
            "You are playing timed chess without access to a chess engine. "
            "Respond immediately with exactly one line: Action: <UCI or claim_draw>. "
            "The action must appear in the legal action list."
        )
        return GenerationRequest(
            messages=(
                Message(role="system", content=system),
                Message(role="user", content=_position_text(context)),
            ),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stop=(),
            seed=context.seed,
            metadata={"harness": self.name},
        )

    def parse_response(
        self, response: GenerationResponse, context: TurnContext
    ) -> AgentDecision:
        return _parse(
            response,
            context,
            require_thought=False,
            harness_name=self.name,
        )


@dataclass(frozen=True, slots=True)
class TimeAwareHarness:
    threshold_seconds: float
    normal: ReActHarness = ReActHarness()
    low_time: ReflexHarness = ReflexHarness()

    def __post_init__(self) -> None:
        if self.threshold_seconds < 0:
            raise ValueError("threshold_seconds must be non-negative")

    @property
    def name(self) -> str:
        return "time_aware"

    @property
    def prompt_hash(self) -> str:
        return _hash_payload(
            {
                "name": self.name,
                "threshold_seconds": self.threshold_seconds,
                "normal": self.normal.prompt_hash,
                "low_time": self.low_time.prompt_hash,
                "template_version": 1,
            }
        )

    def _selected(self, context: TurnContext) -> ReActHarness | ReflexHarness:
        if context.own_seconds <= self.threshold_seconds:
            return self.low_time
        return self.normal

    def build_request(self, context: TurnContext) -> GenerationRequest:
        return self._selected(context).build_request(context)

    def parse_response(
        self, response: GenerationResponse, context: TurnContext
    ) -> AgentDecision:
        decision = self._selected(context).parse_response(response, context)
        metadata = dict(decision.metadata)
        metadata["harness"] = self.name
        metadata["selected_harness"] = self._selected(context).name
        metadata["threshold_seconds"] = self.threshold_seconds
        return AgentDecision(
            action=decision.action,
            raw_output=decision.raw_output,
            thought=decision.thought,
            metadata=metadata,
        )
