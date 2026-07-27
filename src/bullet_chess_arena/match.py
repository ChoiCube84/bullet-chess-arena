from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from bullet_chess_arena.agents import Agent
from bullet_chess_arena.domain import AgentDecision, MatchSpec, TurnContext
from bullet_chess_arena.environment import (
    EnvironmentFactory,
    GymBulletChessFactory,
    TimedSelfPlayEnvironment,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _error_payload(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


class MatchRunner:
    """Run one game while charging exactly the agent decision interval."""

    def __init__(
        self,
        environment_factory: EnvironmentFactory | None = None,
        *,
        timer_ns: Callable[[], int] = time.perf_counter_ns,
        max_decisions: int = 1_000,
    ) -> None:
        if max_decisions <= 0:
            raise ValueError("max_decisions must be positive")
        self.environment_factory = environment_factory or GymBulletChessFactory()
        self.timer_ns = timer_ns
        self.max_decisions = max_decisions

    def play(
        self,
        match: MatchSpec,
        white: Agent,
        black: Agent,
    ) -> dict[str, Any]:
        self._validate_agents(match, white, black)
        started_at = _utc_now()
        env = self.environment_factory.create(match, white.spec, black.spec)
        decision_records: list[dict[str, Any]] = []
        outcome: Mapping[str, Any] | None = None
        info: Mapping[str, Any] = {}
        status = "running"
        runner_error: dict[str, str] | None = None
        observation: Mapping[str, Any] = {}

        try:
            observation, info = env.reset(
                seed=match.seed,
                options={"fen": match.starting_fen},
            )
            terminated = truncated = False

            while not (terminated or truncated):
                if len(decision_records) >= self.max_decisions:
                    raise RuntimeError("maximum decision count exceeded")

                color = str(info["turn"])
                if color not in {"white", "black"}:
                    raise RuntimeError(f"environment returned invalid turn: {color!r}")
                agent = white if color == "white" else black
                base_seed = (
                    match.white_seed if color == "white" else match.black_seed
                )
                if base_seed is None:
                    base_seed = match.seed
                context = TurnContext(
                    observation=observation,
                    info=info,
                    color=color,
                    decision_index=len(decision_records),
                    seed=int(base_seed) + len(decision_records),
                )

                clocks_before = dict(info["remaining_seconds"])
                fen_before = str(info["fen"])
                legal_actions = list(context.legal_actions)
                decision: AgentDecision
                agent_error: dict[str, str] | None = None

                decision_started = self.timer_ns()
                try:
                    decision = agent.choose_move(context)
                    if not isinstance(decision, AgentDecision):
                        raise TypeError("agent must return AgentDecision")
                except Exception as exc:
                    agent_error = _error_payload(exc)
                    decision = AgentDecision(
                        action="",
                        metadata={"agent_error": agent_error},
                    )
                decision_finished = self.timer_ns()
                elapsed_seconds = (decision_finished - decision_started) / 1e9
                if elapsed_seconds < 0:
                    raise RuntimeError("timer returned a non-monotonic value")

                action, conversion_error = self._encode_action(env, decision.action)
                observation, _, terminated, truncated, info = env.step_timed(
                    action,
                    elapsed_seconds,
                )

                decision_records.append(
                    {
                        "decision_index": context.decision_index,
                        "actor": color,
                        "agent": agent.spec.name,
                        "seed": context.seed,
                        "fen_before": fen_before,
                        "clocks_before": clocks_before,
                        "legal_actions": legal_actions,
                        "submitted_action": decision.action,
                        "encoded_action": action,
                        "elapsed_seconds": elapsed_seconds,
                        "raw_output": decision.raw_output,
                        "thought": decision.thought,
                        "agent_metadata": dict(decision.metadata),
                        "agent_error": agent_error,
                        "conversion_error": conversion_error,
                        "environment_event": info.get("event"),
                    }
                )

            outcome = info.get("outcome")
            if not isinstance(outcome, Mapping):
                raise RuntimeError("terminal environment response has no outcome")
            status = "completed"
        except Exception as exc:
            status = "failed"
            runner_error = _error_payload(exc)
        finally:
            trace = self._read_trace(env)
            env.close()

        return {
            "schema_version": 1,
            "run_id": match.run_id,
            "game_id": match.game_id,
            "pair_id": match.pair_id,
            "sequence": match.sequence,
            "started_at": started_at,
            "finished_at": _utc_now(),
            "status": status,
            "arena_commit": match.arena_commit,
            "environment": {
                "package": "gym-bullet-chess",
                "version": self.environment_factory.version,
                "commit": match.environment_commit,
            },
            "white": white.spec.as_dict(),
            "black": black.spec.as_dict(),
            "time_control": match.time_control.as_dict(),
            "seed": match.seed,
            "agent_seeds": {
                "white": match.white_seed,
                "black": match.black_seed,
            },
            "starting_fen": match.starting_fen,
            "decisions": decision_records,
            "episode_trace": trace,
            "outcome": None if outcome is None else dict(outcome),
            "final_remaining_seconds": dict(info.get("remaining_seconds", {})),
            "runner_error": runner_error,
        }

    @staticmethod
    def _validate_agents(match: MatchSpec, white: Agent, black: Agent) -> None:
        if white.spec.name != match.white:
            raise ValueError("white agent does not match MatchSpec")
        if black.spec.name != match.black:
            raise ValueError("black agent does not match MatchSpec")

    @staticmethod
    def _encode_action(
        env: TimedSelfPlayEnvironment, submitted: int | str
    ) -> tuple[int, dict[str, str] | None]:
        try:
            if isinstance(submitted, bool):
                raise TypeError("boolean is not a valid action")
            if isinstance(submitted, int):
                return submitted, None
            if isinstance(submitted, str):
                return env.action_for_uci(submitted.strip().lower()), None
            raise TypeError("action must be an integer or UCI string")
        except Exception as exc:
            # One-past-the-end is illegal in Discrete(n). Passing it through
            # step_timed charges the full decision time and records a forfeit.
            return int(env.action_space.n), _error_payload(exc)

    @staticmethod
    def _read_trace(env: TimedSelfPlayEnvironment) -> list[dict[str, Any]]:
        try:
            return [dict(item) for item in env.unwrapped.episode_trace]
        except Exception:
            return []
