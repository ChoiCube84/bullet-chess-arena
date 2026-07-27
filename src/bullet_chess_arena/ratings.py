from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class EloConfig:
    initial_rating: float = 1200.0
    k_factor: float = 32.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.initial_rating):
            raise ValueError("initial_rating must be finite")
        if not math.isfinite(self.k_factor) or self.k_factor <= 0:
            raise ValueError("k_factor must be finite and positive")


@dataclass(slots=True)
class PlayerStats:
    rating: float
    games: int = 0
    wins: int = 0
    draws: int = 0
    losses: int = 0
    as_white: Counter[str] = field(default_factory=Counter)
    as_black: Counter[str] = field(default_factory=Counter)
    terminations: Counter[str] = field(default_factory=Counter)
    latencies: list[float] = field(default_factory=list)
    final_seconds: list[float] = field(default_factory=list)


def _pool_key(record: Mapping[str, Any]) -> str:
    control = record["time_control"]
    return (
        f"{float(control['initial_seconds']):g}+"
        f"{float(control['increment_seconds']):g}"
    )


def _percentile_95(values: list[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def _score_for_white(result: str) -> float:
    if result == "1-0":
        return 1.0
    if result == "0-1":
        return 0.0
    if result == "1/2-1/2":
        return 0.5
    raise ValueError(f"unsupported chess result: {result!r}")


def rebuild_leaderboards(
    records: Iterable[Mapping[str, Any]],
    config: EloConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Deterministically rebuild independent time-control rating pools."""
    config = config or EloConfig()

    source = list(records)
    game_ids = [str(record.get("game_id")) for record in source]
    if len(game_ids) != len(set(game_ids)):
        raise ValueError("duplicate game_id in rating source")

    ordered = sorted(
        source,
        key=lambda record: (
            str(record.get("finished_at", "")),
            str(record.get("run_id", "")),
            int(record.get("sequence", 0)),
            str(record.get("game_id", "")),
        ),
    )
    pools: dict[str, dict[str, PlayerStats]] = defaultdict(dict)

    for record in ordered:
        if record.get("status") != "completed":
            continue
        outcome = record.get("outcome")
        if not isinstance(outcome, Mapping):
            continue
        result = str(outcome.get("result", ""))
        score_white = _score_for_white(result)
        key = _pool_key(record)
        white = str(record["white"]["name"])
        black = str(record["black"]["name"])
        pool = pools[key]
        white_stats = pool.setdefault(
            white, PlayerStats(rating=config.initial_rating)
        )
        black_stats = pool.setdefault(
            black, PlayerStats(rating=config.initial_rating)
        )

        expected_white = 1.0 / (
            1.0 + 10 ** ((black_stats.rating - white_stats.rating) / 400.0)
        )
        change = config.k_factor * (score_white - expected_white)
        white_stats.rating += change
        black_stats.rating -= change

        termination = str(outcome.get("termination", "unknown"))
        _update_result(white_stats, score_white, "white", termination)
        _update_result(black_stats, 1.0 - score_white, "black", termination)

        for decision in record.get("decisions", []):
            actor_name = str(decision.get("agent", ""))
            if actor_name in pool:
                elapsed = decision.get("elapsed_seconds")
                if isinstance(elapsed, (int, float)) and elapsed >= 0:
                    pool[actor_name].latencies.append(float(elapsed))

        remaining = record.get("final_remaining_seconds") or {}
        for color, name in (("white", white), ("black", black)):
            value = remaining.get(color)
            if isinstance(value, (int, float)) and value >= 0:
                pool[name].final_seconds.append(float(value))

    return {
        key: sorted(
            (_stats_payload(name, stats) for name, stats in pool.items()),
            key=lambda item: (-item["elo"], item["name"]),
        )
        for key, pool in sorted(pools.items())
    }


def _update_result(
    stats: PlayerStats,
    score: float,
    color: str,
    termination: str,
) -> None:
    stats.games += 1
    result_name = "draw"
    if score == 1.0:
        stats.wins += 1
        result_name = "win"
    elif score == 0.0:
        stats.losses += 1
        result_name = "loss"
    else:
        stats.draws += 1
    target = stats.as_white if color == "white" else stats.as_black
    target[result_name] += 1
    stats.terminations[termination] += 1


def _stats_payload(name: str, stats: PlayerStats) -> dict[str, Any]:
    latencies = stats.latencies
    return {
        "name": name,
        "elo": round(stats.rating, 6),
        "games": stats.games,
        "wins": stats.wins,
        "draws": stats.draws,
        "losses": stats.losses,
        "as_white": dict(stats.as_white),
        "as_black": dict(stats.as_black),
        "terminations": dict(stats.terminations),
        "latency_seconds": {
            "mean": statistics.fmean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "p95": _percentile_95(latencies),
            "max": max(latencies) if latencies else None,
        },
        "mean_final_seconds": (
            statistics.fmean(stats.final_seconds) if stats.final_seconds else None
        ),
    }
