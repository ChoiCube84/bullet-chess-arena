from __future__ import annotations

import itertools
import random
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from bullet_chess_arena.domain import MatchSpec, TimeControl

STARTING_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@dataclass(frozen=True, slots=True)
class Opening:
    name: str
    fen: str = STARTING_FEN


def round_robin_schedule(
    agent_names: Iterable[str],
    *,
    run_id: str,
    time_control: TimeControl,
    rounds: int = 1,
    seed: int = 0,
    openings: Iterable[Opening] = (Opening("start"),),
    arena_commit: str | None = None,
    environment_commit: str | None = None,
) -> list[MatchSpec]:
    names = list(agent_names)
    if len(names) != len(set(names)):
        raise ValueError("agent names must be unique")
    if len(names) < 2:
        raise ValueError("at least two agents are required")
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    opening_list = list(openings)
    if not opening_list:
        raise ValueError("at least one opening is required")

    rng = random.Random(seed)
    scheduled: list[MatchSpec] = []
    sequence = 0

    for round_index in range(rounds):
        pairs = list(itertools.combinations(names, 2))
        rng.shuffle(pairs)
        for pair_index, (first, second) in enumerate(pairs):
            opening = opening_list[
                (round_index * len(pairs) + pair_index) % len(opening_list)
            ]
            pair_seed = rng.randrange(0, 2**31)
            pair_key = (
                f"{run_id}:{round_index}:{pair_index}:{first}:{second}:"
                f"{opening.name}:{pair_seed}"
            )
            pair_id = str(uuid.uuid5(uuid.NAMESPACE_URL, pair_key))
            agent_seeds = {
                first: rng.randrange(0, 2**31),
                second: rng.randrange(0, 2**31),
            }

            for white, black in ((first, second), (second, first)):
                game_key = f"{pair_id}:{white}:{black}"
                game_id = str(uuid.uuid5(uuid.NAMESPACE_URL, game_key))
                scheduled.append(
                    MatchSpec(
                        run_id=run_id,
                        game_id=game_id,
                        pair_id=pair_id,
                        sequence=sequence,
                        white=white,
                        black=black,
                        time_control=time_control,
                        seed=pair_seed,
                        starting_fen=opening.fen,
                        white_seed=agent_seeds[white],
                        black_seed=agent_seeds[black],
                        arena_commit=arena_commit,
                        environment_commit=environment_commit,
                    )
                )
                sequence += 1

    return scheduled
