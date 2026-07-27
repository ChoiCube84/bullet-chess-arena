from __future__ import annotations

import subprocess
from collections.abc import Callable
from itertools import groupby
from pathlib import Path
from typing import Any

from bullet_chess_arena.config import ArenaConfig
from bullet_chess_arena.match import MatchRunner
from bullet_chess_arena.schedule import round_robin_schedule
from bullet_chess_arena.server import ManagedServerGroup
from bullet_chess_arena.storage import JsonlGameStore

ENVIRONMENT_COMMIT = "18efd827a5322a38ffb462a724737dde0e1c85e6"


def current_git_commit(path: str | Path = ".") -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=path,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def run_tournament(
    config: ArenaConfig,
    *,
    runner: MatchRunner | None = None,
    on_game: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Run missing games sequentially and persist each result before continuing."""

    config.validate()
    store = JsonlGameStore(config.run.games_path)
    completed_ids = store.game_ids()
    schedule = round_robin_schedule(
        [agent.name for agent in config.agents],
        run_id=config.run.run_id,
        time_control=config.time_control,
        rounds=config.run.rounds,
        seed=config.run.seed,
        openings=config.openings,
        arena_commit=current_git_commit(),
        environment_commit=ENVIRONMENT_COMMIT,
    )
    match_runner = runner or MatchRunner()
    new_records: list[dict[str, Any]] = []

    for _, paired_games in groupby(schedule, key=lambda item: item.pair_id):
        missing_games = [
            match for match in paired_games if match.game_id not in completed_ids
        ]
        if not missing_games:
            continue
        participant_names = {
            missing_games[0].white,
            missing_games[0].black,
        }
        with ManagedServerGroup(config.server_specs(participant_names)):
            for match in missing_games:
                white = config.agent_by_name(match.white).build_agent()
                black = config.agent_by_name(match.black).build_agent()
                try:
                    record = match_runner.play(match, white, black)
                finally:
                    white.close()
                    black.close()

                store.append(record)
                completed_ids.add(match.game_id)
                new_records.append(record)
                if on_game is not None:
                    on_game(record)

                if (
                    record["status"] != "completed"
                    and not config.run.continue_on_runner_error
                ):
                    raise RuntimeError(
                        f"game {match.game_id} failed: "
                        f"{record.get('runner_error')}"
                    )

    return new_records
