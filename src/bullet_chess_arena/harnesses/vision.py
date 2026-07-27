from __future__ import annotations

import base64
import io
from dataclasses import dataclass

from bullet_chess_arena.backends.base import (
    GenerationRequest,
    GenerationResponse,
    Message,
)
from bullet_chess_arena.domain import AgentDecision, TurnContext
from bullet_chess_arena.harnesses.standard import (
    ReflexHarness,
    _hash_payload,
    _parse,
)


def _board_data_url(context: TurnContext) -> str:
    board_image = context.observation.get("board_image")
    if board_image is None:
        raise ValueError("vision harness requires observation['board_image']")
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("vision harness requires Pillow") from exc
    buffer = io.BytesIO()
    Image.fromarray(board_image).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@dataclass(frozen=True, slots=True)
class VisionReActHarness:
    max_tokens: int = 96
    temperature: float = 0.0
    max_thought_words: int = 32

    @property
    def name(self) -> str:
        return "vision_react"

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
        info = context.info
        clocks = info["remaining_seconds"]
        text = "\n".join(
            (
                f"Turn: {info['turn']}",
                f"White clock: {float(clocks['white']):.3f}s",
                f"Black clock: {float(clocks['black']):.3f}s",
                f"Legal actions: {' '.join(context.legal_actions)}",
                "Read the board image and choose one legal action.",
            )
        )
        system = (
            "You are playing timed chess from a board image without access to a "
            "chess engine. All visual analysis and reasoning consumes your clock. "
            "Output exactly two lines:\n"
            f"Thought: <at most {self.max_thought_words} words>\n"
            "Action: <UCI or claim_draw>"
        )
        content = (
            {"type": "text", "text": text},
            {
                "type": "image_url",
                "image_url": {"url": _board_data_url(context)},
            },
        )
        return GenerationRequest(
            messages=(
                Message(role="system", content=system),
                Message(role="user", content=content),
            ),
            max_tokens=self.max_tokens,
            temperature=self.temperature,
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
class VisionTimeAwareHarness:
    threshold_seconds: float
    normal: VisionReActHarness = VisionReActHarness()
    low_time: ReflexHarness = ReflexHarness()

    def __post_init__(self) -> None:
        if self.threshold_seconds < 0:
            raise ValueError("threshold_seconds must be non-negative")

    @property
    def name(self) -> str:
        return "vision_time_aware"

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

    def _selected(self, context: TurnContext) -> VisionReActHarness | ReflexHarness:
        if context.own_seconds <= self.threshold_seconds:
            return self.low_time
        return self.normal

    def build_request(self, context: TurnContext) -> GenerationRequest:
        return self._selected(context).build_request(context)

    def parse_response(
        self, response: GenerationResponse, context: TurnContext
    ) -> AgentDecision:
        selected = self._selected(context)
        decision = selected.parse_response(response, context)
        metadata = dict(decision.metadata)
        metadata.update(
            {
                "harness": self.name,
                "selected_harness": selected.name,
                "threshold_seconds": self.threshold_seconds,
            }
        )
        return AgentDecision(
            action=decision.action,
            raw_output=decision.raw_output,
            thought=decision.thought,
            metadata=metadata,
        )
