from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urljoin, urlparse

from bullet_chess_arena.resources import GpuAllocation


@dataclass(frozen=True, slots=True)
class ServerSpec:
    name: str
    command: tuple[str, ...]
    endpoint: str
    gpu_devices: tuple[int, ...]
    health_path: str = "/v1/models"
    startup_timeout_seconds: float = 300.0
    shutdown_timeout_seconds: float = 20.0
    environment: Mapping[str, str] = field(default_factory=dict)
    log_path: Path = Path("data/server-logs/server.log")

    def __post_init__(self) -> None:
        if not self.name or not self.command:
            raise ValueError("server name and command must not be empty")
        GpuAllocation(self.gpu_devices)
        parsed = urlparse(self.endpoint)
        if parsed.scheme != "http" or parsed.hostname not in {
            "127.0.0.1",
            "::1",
            "localhost",
        }:
            raise ValueError("managed server endpoint must be loopback HTTP")
        if self.startup_timeout_seconds <= 0:
            raise ValueError("startup timeout must be positive")
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("shutdown timeout must be positive")

    @property
    def health_url(self) -> str:
        return urljoin(f"{self.endpoint.rstrip('/')}/", self.health_path)


class ManagedServer(AbstractContextManager["ManagedServer"]):
    """Own one local model-server process without invoking a shell."""

    def __init__(self, spec: ServerSpec) -> None:
        self.spec = spec
        self.process: subprocess.Popen[bytes] | None = None
        self._log_handle = None

    def start(self) -> None:
        if self.process is not None:
            raise RuntimeError(f"server is already started: {self.spec.name}")
        self.spec.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.spec.log_path.open("ab", buffering=0)
        environment = dict(os.environ)
        environment.update(self.spec.environment)
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(
            str(device) for device in self.spec.gpu_devices
        )
        self.process = subprocess.Popen(
            list(self.spec.command),
            stdin=subprocess.DEVNULL,
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        try:
            self._wait_until_ready()
        except Exception:
            self.stop()
            raise

    def _wait_until_ready(self) -> None:
        deadline = time.monotonic() + self.spec.startup_timeout_seconds
        last_error = "not contacted"
        while time.monotonic() < deadline:
            assert self.process is not None
            return_code = self.process.poll()
            if return_code is not None:
                raise RuntimeError(
                    f"server {self.spec.name} exited during startup with "
                    f"status {return_code}; log: {self.spec.log_path}"
                )
            try:
                with urllib.request.urlopen(
                    self.spec.health_url, timeout=1.0
                ) as response:
                    if 200 <= response.status < 300:
                        return
                    last_error = f"HTTP {response.status}"
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = str(exc)
            time.sleep(0.2)
        raise TimeoutError(
            f"server {self.spec.name} did not become ready: {last_error}; "
            f"log: {self.spec.log_path}"
        )

    def stop(self) -> None:
        process = self.process
        self.process = None
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=self.spec.shutdown_timeout_seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None

    def __enter__(self) -> ManagedServer:
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stop()


class ManagedServerGroup(AbstractContextManager["ManagedServerGroup"]):
    def __init__(self, specs: tuple[ServerSpec, ...]) -> None:
        self.servers = tuple(ManagedServer(spec) for spec in specs)
        self._started: list[ManagedServer] = []

    def __enter__(self) -> ManagedServerGroup:
        try:
            for server in self.servers:
                server.start()
                self._started.append(server)
        except Exception:
            self._stop_all()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._stop_all()

    def _stop_all(self) -> None:
        for server in reversed(self._started):
            server.stop()
        self._started.clear()
