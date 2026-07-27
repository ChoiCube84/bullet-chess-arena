from __future__ import annotations

import unittest
from types import SimpleNamespace

from bullet_chess_arena.agents import ScriptedAgent
from bullet_chess_arena.domain import AgentSpec, MatchSpec, TimeControl
from bullet_chess_arena.match import MatchRunner
from bullet_chess_arena.schedule import STARTING_FEN


def agent_spec(name: str) -> AgentSpec:
    return AgentSpec(
        name=name,
        model_id=f"{name}-model",
        backend="scripted",
        harness="scripted",
        prompt_hash="test-hash",
    )


class FakeEnvironment:
    def __init__(self) -> None:
        self.action_space = SimpleNamespace(n=10)
        self.unwrapped = self
        self.episode_trace: list[dict] = []
        self.closed = False

    def reset(self, *, seed=None, options=None):
        return {}, self._info(outcome=None, event="reset")

    def action_for_uci(self, uci: str) -> int:
        if uci != "e2e4":
            raise ValueError("invalid UCI")
        return 1

    def step_timed(self, action: int, elapsed_seconds: float):
        illegal = action == self.action_space.n
        outcome = {
            "winner": "black" if illegal else "white",
            "result": "0-1" if illegal else "1-0",
            "termination": "action_out_of_bounds" if illegal else "checkmate",
        }
        self.episode_trace.append(
            {
                "actor": "white",
                "action": action,
                "elapsed_seconds": elapsed_seconds,
                "event": outcome["termination"],
            }
        )
        return {}, (-1.0 if illegal else 1.0), True, False, self._info(
            outcome=outcome,
            event=outcome["termination"],
        )

    def close(self) -> None:
        self.closed = True

    @staticmethod
    def _info(*, outcome, event):
        return {
            "turn": "white",
            "fen": STARTING_FEN,
            "remaining_seconds": {"white": 10.0, "black": 10.0},
            "legal_moves_uci": ("e2e4",),
            "can_claim_draw": False,
            "event": event,
            "outcome": outcome,
        }


class FakeFactory:
    version = "test"

    def __init__(self) -> None:
        self.environment = FakeEnvironment()

    def create(self, match, white, black):
        return self.environment


def match_spec() -> MatchSpec:
    return MatchSpec(
        run_id="run",
        game_id="game",
        sequence=0,
        white="white-agent",
        black="black-agent",
        time_control=TimeControl(10),
        seed=7,
        starting_fen=STARTING_FEN,
        white_seed=11,
        black_seed=13,
    )


class MatchRunnerTests(unittest.TestCase):
    def test_malformed_output_is_charged_and_forfeited(self):
        factory = FakeFactory()
        timer = iter((1_000_000_000, 1_250_000_000))
        runner = MatchRunner(factory, timer_ns=lambda: next(timer))
        white = ScriptedAgent(agent_spec("white-agent"), ["not-a-move"])
        black = ScriptedAgent(agent_spec("black-agent"), ["e2e4"])

        record = runner.play(match_spec(), white, black)

        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["outcome"]["winner"], "black")
        self.assertEqual(record["outcome"]["termination"], "action_out_of_bounds")
        self.assertAlmostEqual(record["decisions"][0]["elapsed_seconds"], 0.25)
        self.assertEqual(record["decisions"][0]["encoded_action"], 10)
        self.assertIsNotNone(record["decisions"][0]["conversion_error"])
        self.assertTrue(factory.environment.closed)

    def test_agent_exception_is_not_silently_scored_as_draw(self):
        factory = FakeFactory()
        timer = iter((0, 50_000_000))
        runner = MatchRunner(factory, timer_ns=lambda: next(timer))
        white = ScriptedAgent(agent_spec("white-agent"), [])
        black = ScriptedAgent(agent_spec("black-agent"), ["e2e4"])

        record = runner.play(match_spec(), white, black)

        self.assertEqual(record["outcome"]["result"], "0-1")
        self.assertEqual(record["outcome"]["termination"], "action_out_of_bounds")
        self.assertEqual(record["decisions"][0]["agent_error"]["type"], "RuntimeError")
        self.assertIsNone(record["runner_error"])


if __name__ == "__main__":
    unittest.main()
