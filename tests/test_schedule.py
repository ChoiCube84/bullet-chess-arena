from __future__ import annotations

import unittest

from bullet_chess_arena.domain import TimeControl
from bullet_chess_arena.schedule import Opening, round_robin_schedule


class ScheduleTests(unittest.TestCase):
    def test_round_robin_is_deterministic_and_color_paired(self):
        kwargs = {
            "run_id": "research-run",
            "time_control": TimeControl(60, 1),
            "rounds": 1,
            "seed": 42,
            "openings": [Opening("opening-a", "custom-fen")],
        }
        first = round_robin_schedule(["a", "b", "c"], **kwargs)
        second = round_robin_schedule(["a", "b", "c"], **kwargs)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 6)

        for index in range(0, len(first), 2):
            game_a, game_b = first[index : index + 2]
            self.assertEqual(game_a.pair_id, game_b.pair_id)
            self.assertEqual(game_a.seed, game_b.seed)
            self.assertEqual(game_a.starting_fen, game_b.starting_fen)
            self.assertEqual(game_a.white, game_b.black)
            self.assertEqual(game_a.black, game_b.white)
            seeds_a = {
                game_a.white: game_a.white_seed,
                game_a.black: game_a.black_seed,
            }
            seeds_b = {
                game_b.white: game_b.white_seed,
                game_b.black: game_b.black_seed,
            }
            self.assertEqual(seeds_a, seeds_b)


if __name__ == "__main__":
    unittest.main()
