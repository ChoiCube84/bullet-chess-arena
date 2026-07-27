from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import tomllib

from bullet_chess_arena.agents import HarnessAgent
from bullet_chess_arena.backends.llama_cpp import LlamaCppBackend
from bullet_chess_arena.backends.local_chat import LocalChatBackend
from bullet_chess_arena.domain import AgentSpec, TimeControl
from bullet_chess_arena.harnesses.base import Harness
from bullet_chess_arena.harnesses.standard import (
    ReActHarness,
    ReflexHarness,
    TimeAwareHarness,
)
from bullet_chess_arena.harnesses.vision import (
    VisionReActHarness,
    VisionTimeAwareHarness,
)
from bullet_chess_arena.resources import GpuAllocation, ResourcePolicy
from bullet_chess_arena.schedule import Opening
from bullet_chess_arena.server import ServerSpec


@dataclass(frozen=True, slots=True)
class RunConfig:
    run_id: str
    games_path: Path
    rounds: int
    seed: int
    continue_on_runner_error: bool = False
    manage_servers: bool = False


@dataclass(frozen=True, slots=True)
class AgentConfig:
    name: str
    model_id: str
    backend: str
    harness: str
    modality: str = "text"
    gpu_devices: tuple[int, ...] = ()
    backend_options: Mapping[str, Any] = field(default_factory=dict)
    harness_options: Mapping[str, Any] = field(default_factory=dict)
    server_options: Mapping[str, Any] = field(default_factory=dict)

    def build_harness(self) -> Harness:
        options = dict(self.harness_options)
        if self.harness == "react":
            return ReActHarness(**options)
        if self.harness == "reflex":
            return ReflexHarness(**options)
        if self.harness == "time_aware":
            return TimeAwareHarness(**options)
        if self.harness == "vision_react":
            return VisionReActHarness(**options)
        if self.harness == "vision_time_aware":
            return VisionTimeAwareHarness(**options)
        raise ValueError(f"unsupported harness: {self.harness}")

    def build_agent(self) -> HarnessAgent:
        harness = self.build_harness()
        if self.backend == "local_chat":
            backend = LocalChatBackend(
                endpoint=str(self.backend_options["endpoint"]),
                model=self.model_id,
                timeout_seconds=float(
                    self.backend_options.get("timeout_seconds", 120.0)
                ),
                allow_remote=bool(self.backend_options.get("allow_remote", False)),
            )
        elif self.backend == "llama_cpp":
            backend = LlamaCppBackend(
                model_path=str(self.backend_options["model_path"]),
                context_size=int(self.backend_options.get("context_size", 8192)),
                gpu_layers=int(self.backend_options.get("gpu_layers", -1)),
                tensor_split=tuple(
                    float(value)
                    for value in self.backend_options.get("tensor_split", ())
                ),
                chat_format=self.backend_options.get("chat_format"),
                verbose=bool(self.backend_options.get("verbose", False)),
            )
        else:
            raise ValueError(f"unsupported backend: {self.backend}")

        spec = AgentSpec(
            name=self.name,
            model_id=self.model_id,
            provider="local",
            backend=self.backend,
            harness=harness.name,
            prompt_hash=harness.prompt_hash,
            modality=self.modality,
            parameters={
                "gpu_devices": list(self.gpu_devices),
                "backend_options": _public_backend_options(self.backend_options),
                "harness_options": dict(self.harness_options),
                "server_options": _public_backend_options(self.server_options),
            },
        )
        return HarnessAgent(spec=spec, backend=backend, harness=harness)


@dataclass(frozen=True, slots=True)
class ArenaConfig:
    run: RunConfig
    time_control: TimeControl
    resource_policy: ResourcePolicy
    agents: tuple[AgentConfig, ...]
    openings: tuple[Opening, ...]

    def validate(self) -> None:
        if not self.run.run_id.strip():
            raise ValueError("run.id must not be empty")
        if self.run.rounds <= 0:
            raise ValueError("run.rounds must be positive")
        if len(self.agents) < 2:
            raise ValueError("at least two agents are required")
        names = [agent.name for agent in self.agents]
        if len(names) != len(set(names)):
            raise ValueError("agent names must be unique")
        if not self.openings:
            raise ValueError("at least one opening is required")

        allocations = {
            agent.name: GpuAllocation(agent.gpu_devices) for agent in self.agents
        }
        for index, first in enumerate(self.agents):
            if first.modality not in {"text", "vision"}:
                raise ValueError(
                    f"{first.name}: modality must be 'text' or 'vision'"
                )
            if (
                len(allocations[first.name].devices)
                > self.resource_policy.max_gpus_per_model
            ):
                raise ValueError(
                    f"{first.name}: model allocation exceeds resource policy"
                )
            first.build_harness()
            _validate_backend_options(first)
            if first.server_options and first.backend != "local_chat":
                raise ValueError(
                    f"{first.name}: managed servers require the local_chat backend"
                )
            if first.harness.startswith("vision_") and first.modality != "vision":
                raise ValueError(
                    f"{first.name}: a vision harness requires modality='vision'"
                )
            if first.modality == "vision" and first.backend == "llama_cpp":
                raise ValueError(
                    f"{first.name}: direct llama_cpp vision is not supported; "
                    "use a local OpenAI-compatible multimodal server"
                )
            for second in self.agents[index + 1 :]:
                if allocations[first.name].devices and allocations[second.name].devices:
                    self.resource_policy.validate_pair(
                        allocations[first.name], allocations[second.name]
                    )

        if self.run.manage_servers:
            self.server_specs()

    def agent_by_name(self, name: str) -> AgentConfig:
        for agent in self.agents:
            if agent.name == name:
                return agent
        raise KeyError(name)

    def server_specs(
        self, agent_names: set[str] | None = None
    ) -> tuple[ServerSpec, ...]:
        if not self.run.manage_servers:
            return ()
        specs: list[ServerSpec] = []
        for agent in self.agents:
            if agent_names is not None and agent.name not in agent_names:
                continue
            if not agent.server_options:
                continue
            options = agent.server_options
            command = options.get("command")
            if isinstance(command, str) or not command:
                raise ValueError(
                    f"{agent.name}: server_options.command must be an array"
                )
            specs.append(
                ServerSpec(
                    name=agent.name,
                    command=tuple(str(value) for value in command),
                    endpoint=str(agent.backend_options["endpoint"]),
                    gpu_devices=agent.gpu_devices,
                    health_path=str(options.get("health_path", "/v1/models")),
                    startup_timeout_seconds=float(
                        options.get("startup_timeout_seconds", 300)
                    ),
                    shutdown_timeout_seconds=float(
                        options.get("shutdown_timeout_seconds", 20)
                    ),
                    environment={
                        str(key): str(value)
                        for key, value in (options.get("environment") or {}).items()
                    },
                    log_path=Path(
                        options.get("log_path", f"data/server-logs/{agent.name}.log")
                    ),
                )
            )
        return tuple(specs)


def load_config(path: str | Path) -> ArenaConfig:
    config_path = Path(path)
    with config_path.open("rb") as handle:
        raw = tomllib.load(handle)

    run_raw = raw.get("run") or {}
    time_raw = raw.get("time_control") or {}
    resource_raw = raw.get("resources") or {}
    agents_raw = raw.get("agents") or []
    openings_raw = raw.get("openings") or [{"name": "start"}]

    config = ArenaConfig(
        run=RunConfig(
            run_id=str(run_raw["id"]),
            games_path=Path(run_raw.get("games_path", "data/games.jsonl")),
            rounds=int(run_raw.get("rounds", 1)),
            seed=int(run_raw.get("seed", 0)),
            continue_on_runner_error=bool(
                run_raw.get("continue_on_runner_error", False)
            ),
            manage_servers=bool(run_raw.get("manage_servers", False)),
        ),
        time_control=TimeControl(
            initial_seconds=float(time_raw.get("initial_seconds", 60.0)),
            increment_seconds=float(time_raw.get("increment_seconds", 0.0)),
        ),
        resource_policy=ResourcePolicy(
            max_gpus_per_model=int(
                resource_raw.get("max_gpus_per_model", 2)
            ),
            require_disjoint_opponents=bool(
                resource_raw.get("require_disjoint_opponents", True)
            ),
        ),
        agents=tuple(
            AgentConfig(
                name=str(item["name"]),
                model_id=str(item["model_id"]),
                backend=str(item["backend"]),
                harness=str(item.get("harness", "react")),
                modality=str(item.get("modality", "text")),
                gpu_devices=tuple(int(value) for value in item.get("gpu_devices", ())),
                backend_options=dict(item.get("backend_options") or {}),
                harness_options=dict(item.get("harness_options") or {}),
                server_options=dict(item.get("server_options") or {}),
            )
            for item in agents_raw
        ),
        openings=tuple(
            Opening(
                name=str(item["name"]),
                fen=str(item.get("fen", Opening("start").fen)),
            )
            for item in openings_raw
        ),
    )
    config.validate()
    return config


def _validate_backend_options(agent: AgentConfig) -> None:
    if agent.backend == "local_chat":
        if not agent.backend_options.get("endpoint"):
            raise ValueError(f"{agent.name}: local_chat requires endpoint")
        # This performs URL and local-only validation without contacting a server.
        LocalChatBackend(
            endpoint=str(agent.backend_options["endpoint"]),
            model=agent.model_id,
            timeout_seconds=float(agent.backend_options.get("timeout_seconds", 120)),
            allow_remote=bool(agent.backend_options.get("allow_remote", False)),
        )
        return
    if agent.backend == "llama_cpp":
        if not agent.backend_options.get("model_path"):
            raise ValueError(f"{agent.name}: llama_cpp requires model_path")
        if len(agent.backend_options.get("tensor_split", ())) > 2:
            raise ValueError(f"{agent.name}: tensor_split supports at most two GPUs")
        return
    raise ValueError(f"{agent.name}: unsupported backend {agent.backend!r}")


def _public_backend_options(options: Mapping[str, Any]) -> dict[str, Any]:
    blocked = {"api_key", "token", "authorization"}
    return {
        str(key): value
        for key, value in options.items()
        if str(key).lower() not in blocked
    }
