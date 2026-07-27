from __future__ import annotations

import importlib.util
import unittest

from bullet_chess_arena.agents import ScriptedAgent
from bullet_chess_arena.domain import AgentSpec, MatchSpec, TimeControl, TurnContext
from bullet_chess_arena.environment import GymBulletChessFactory
from bullet_chess_arena.harnesses.vision import VisionReActHarness
from bullet_chess_arena.match import MatchRunner

HAS_ENVIRONMENT = (
    importlib.util.find_spec("gymnasium") is not None
    and importlib.util.find_spec("gym_bullet_chess") is not None
)


def spec(name: str, modality: str = "text") -> AgentSpec:
    return AgentSpec(
        name=name,
        model_id="scripted",
        backend="scripted",
        harness="scripted",
        prompt_hash="integration",
        modality=modality,
    )


@unittest.skipUnless(HAS_ENVIRONMENT, "gym-bullet-chess is not installed")
class RenewedEnvironmentIntegrationTests(unittest.TestCase):
    def test_outcome_comes_from_real_environment(self):
        # White has Qg7# in one. No model or engine is loaded.
        match = MatchSpec(
            run_id="integration",
            game_id="mate",
            sequence=0,
            white="white",
            black="black",
            time_control=TimeControl(10),
            seed=1,
            starting_fen="7k/Q7/5K2/8/8/8/8/8 w - - 0 1",
        )
        white = ScriptedAgent(spec("white"), ["a7g7"])
        black = ScriptedAgent(spec("black"), [])
        timer = iter((0, 0))

        record = MatchRunner(timer_ns=lambda: next(timer)).play(
            match,
            white,
            black,
        )

        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["outcome"]["result"], "1-0")
        self.assertEqual(record["outcome"]["termination"], "checkmate")
        self.assertEqual(record["episode_trace"][0]["uci"], "a7g7")


    def test_real_board_image_becomes_openai_vision_content(self):
        match = MatchSpec(
            run_id="vision-integration",
            game_id="vision-request",
            sequence=0,
            white="vision",
            black="text",
            time_control=TimeControl(10),
            seed=7,
            starting_fen=(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/"
                "RNBQKBNR w KQkq - 0 1"
            ),
        )
        factory = GymBulletChessFactory()
        env = factory.create(
            match,
            spec("vision", modality="vision"),
            spec("text"),
        )
        try:
            observation, info = env.reset(
                seed=match.seed,
                options={"fen": match.starting_fen},
            )
            context = TurnContext(
                observation=observation,
                info=info,
                color="white",
                decision_index=0,
                seed=7,
            )
            request = VisionReActHarness().build_request(context)
        finally:
            env.close()

        content = request.messages[-1].content
        self.assertIsInstance(content, tuple)
        assert isinstance(content, tuple)
        self.assertEqual(content[0]["type"], "text")
        self.assertEqual(content[1]["type"], "image_url")
        self.assertTrue(
            content[1]["image_url"]["url"].startswith("data:image/png;base64,")
        )

if __name__ == "__main__":
    unittest.main()
