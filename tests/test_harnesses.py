from __future__ import annotations

import unittest

from bullet_chess_arena.backends.base import GenerationResponse
from bullet_chess_arena.domain import TurnContext
from bullet_chess_arena.harnesses.standard import ReActHarness, TimeAwareHarness


def context(own_seconds: float) -> TurnContext:
    return TurnContext(
        observation={},
        info={
            "fen": "test-fen",
            "turn": "white",
            "remaining_seconds": {"white": own_seconds, "black": 20.0},
            "legal_moves_uci": ("e2e4", "d2d4"),
            "can_claim_draw": False,
        },
        color="white",
        decision_index=0,
        seed=123,
    )


class HarnessTests(unittest.TestCase):
    def test_react_parses_only_explicit_action_line(self):
        harness = ReActHarness()
        valid = harness.parse_response(
            GenerationResponse("Thought: Take center\nAction: e2e4"),
            context(20),
        )
        malformed = harness.parse_response(
            GenerationResponse("I choose e2e4"),
            context(20),
        )

        self.assertEqual(valid.action, "e2e4")
        self.assertTrue(valid.metadata["parse_valid"])
        self.assertEqual(malformed.action, "")
        self.assertFalse(malformed.metadata["parse_valid"])

    def test_time_aware_switches_harness_at_threshold(self):
        harness = TimeAwareHarness(threshold_seconds=5.0)
        normal_request = harness.build_request(context(6.0))
        urgent_request = harness.build_request(context(5.0))
        urgent_decision = harness.parse_response(
            GenerationResponse("Action: e2e4"),
            context(5.0),
        )

        self.assertGreater(normal_request.max_tokens, urgent_request.max_tokens)
        self.assertEqual(normal_request.seed, 123)
        self.assertEqual(
            urgent_decision.metadata["selected_harness"],
            "reflex",
        )


if __name__ == "__main__":
    unittest.main()
