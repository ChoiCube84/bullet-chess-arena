from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from bullet_chess_arena.ratings import rebuild_leaderboards
from bullet_chess_arena.storage import DuplicateGameError, JsonlGameStore


def game(game_id: str, initial_seconds: float, result: str) -> dict:
    return {
        "game_id": game_id,
        "run_id": "run",
        "sequence": 0,
        "finished_at": f"2026-07-27T00:00:0{game_id}+00:00",
        "status": "completed",
        "white": {"name": "alpha"},
        "black": {"name": "beta"},
        "time_control": {
            "initial_seconds": initial_seconds,
            "increment_seconds": 0.0,
        },
        "outcome": {
            "result": result,
            "winner": "white" if result == "1-0" else None,
            "termination": "checkmate",
        },
        "decisions": [
            {"agent": "alpha", "elapsed_seconds": 0.1},
            {"agent": "beta", "elapsed_seconds": 0.2},
        ],
        "final_remaining_seconds": {"white": 1.0, "black": 0.5},
    }


class StorageAndRatingTests(unittest.TestCase):
    def test_store_rejects_duplicate_game(self):
        with tempfile.TemporaryDirectory() as directory:
            store = JsonlGameStore(Path(directory) / "games.jsonl")
            store.append(game("1", 60, "1-0"))
            with self.assertRaises(DuplicateGameError):
                store.append(game("1", 60, "1-0"))
            self.assertEqual(len(store.records()), 1)

    def test_ratings_are_separate_per_time_control(self):
        leaderboards = rebuild_leaderboards(
            [
                game("1", 60, "1-0"),
                game("2", 180, "1-0"),
            ]
        )

        self.assertEqual(set(leaderboards), {"60+0", "180+0"})
        for players in leaderboards.values():
            self.assertEqual(players[0]["name"], "alpha")
            self.assertEqual(players[0]["elo"], 1216.0)
            self.assertEqual(players[0]["latency_seconds"]["p95"], 0.1)

    def test_failed_games_do_not_enter_elo(self):
        failed = game("3", 60, "1-0")
        failed["status"] = "failed"
        self.assertEqual(rebuild_leaderboards([failed]), {})


if __name__ == "__main__":
    unittest.main()
