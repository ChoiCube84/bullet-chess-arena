from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Client
from typing import Optional


@dataclass(frozen=True)
class LlamaModelKey:
    model_path: str
    n_ctx: int
    n_gpu_layers: int
    mmproj_path: Optional[str] = None
    chat_handler: Optional[str] = None

    def id(self) -> str:
        mmproj = self.mmproj_path or ""
        handler = self.chat_handler or ""
        return (
            f"{self.model_path}|mmproj={mmproj}|handler={handler}"
            f"|ctx={self.n_ctx}|gpu_layers={self.n_gpu_layers}"
        )


@dataclass
class LlamaServerHandle:
    key: LlamaModelKey
    host: str
    port: int
    authkey: str


class LlamaServerPool:
    """Keeps up to N llama.cpp RPC servers alive.

    - acquire(key): returns a handle; blocks until slot available.
    - release(handle): decrements refcount.

    Eviction policy: LRU among idle (refcount==0) servers when a new key is requested.
    """

    def __init__(
        self,
        *,
        capacity: int,
        host: str = "127.0.0.1",
        base_port: int = 5555,
        authkey: str = "bullet-chess-arena",
        gpu_devices: Optional[list[str]] = None,
        log_dir: str = "data/servers",
        startup_timeout_s: float = 30.0,
    ):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")

        self.capacity = int(capacity)
        self.host = host
        self.base_port = int(base_port)
        self.authkey = authkey
        self.gpu_devices = gpu_devices
        self.log_dir = log_dir
        self.startup_timeout_s = float(startup_timeout_s)

        os.makedirs(self.log_dir, exist_ok=True)

        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)

        # key_id -> server record
        self._servers: dict[str, dict] = {}

        self._gpu_free: list[int] = []
        if self.gpu_devices:
            self._gpu_free = list(range(len(self.gpu_devices)))

    def acquire(self, key: LlamaModelKey) -> LlamaServerHandle:
        key_id = key.id()
        with self._cv:
            # already loaded
            if key_id in self._servers:
                s = self._servers[key_id]
                s["refcount"] += 1
                s["last_used"] = time.time()
                return LlamaServerHandle(
                    key=key,
                    host=self.host,
                    port=int(s["port"]),
                    authkey=self.authkey,
                )

            while True:
                # free slot
                if len(self._servers) < self.capacity:
                    port = self._allocate_port()
                    slot = self._allocate_gpu_slot()
                    proc = self._start_server(key=key, port=port, gpu_slot=slot)
                    self._servers[key_id] = {
                        "key": key,
                        "port": port,
                        "proc": proc,
                        "refcount": 1,
                        "last_used": time.time(),
                        "gpu_slot": slot,
                    }
                    return LlamaServerHandle(
                        key=key,
                        host=self.host,
                        port=port,
                        authkey=self.authkey,
                    )

                # evict idle LRU
                victim_id = self._pick_idle_lru()
                if victim_id is not None:
                    self._stop_server(self._servers[victim_id])
                    del self._servers[victim_id]
                    continue

                # no idle servers to evict, wait for release
                self._cv.wait(timeout=1.0)

    def release(self, handle: LlamaServerHandle) -> None:
        key_id = handle.key.id()
        with self._cv:
            s = self._servers.get(key_id)
            if s is None:
                return
            s["refcount"] = max(0, int(s["refcount"]) - 1)
            s["last_used"] = time.time()
            self._cv.notify_all()

    def shutdown(self) -> None:
        with self._cv:
            for s in list(self._servers.values()):
                self._stop_server(s)
            self._servers.clear()
            self._cv.notify_all()

    def _pick_idle_lru(self) -> Optional[str]:
        idle = [
            (sid, s)
            for sid, s in self._servers.items()
            if int(s.get("refcount", 0)) == 0
        ]
        if not idle:
            return None
        idle.sort(key=lambda t: float(t[1].get("last_used", 0.0)))
        return idle[0][0]

    def _allocate_port(self) -> int:
        # Try a small range starting from base_port.
        for port in range(self.base_port, self.base_port + 200):
            if self._is_port_free(port):
                return port
        raise RuntimeError("No free port found for llama RPC server")

    def _is_port_free(self, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((self.host, port))
            except OSError:
                return False
        return True

    def _start_server(
        self, *, key: LlamaModelKey, port: int, gpu_slot: Optional[int]
    ) -> subprocess.Popen:
        log_path = os.path.join(self.log_dir, f"llama_rpc_{port}.log")
        log_f = open(log_path, "ab", buffering=0)

        cmd = [
            sys.executable,
            "-m",
            "bullet_chess_arena.inference.llama_rpc",
            "--model",
            key.model_path,
            "--host",
            self.host,
            "--port",
            str(port),
            "--authkey",
            self.authkey,
            "--n-ctx",
            str(key.n_ctx),
            "--n-gpu-layers",
            str(key.n_gpu_layers),
        ]

        if key.mmproj_path:
            cmd.extend(["--mmproj", key.mmproj_path])
            cmd.extend(["--chat-handler", key.chat_handler or "auto"])

        env = os.environ.copy()
        if self.gpu_devices is not None and gpu_slot is not None:
            if 0 <= gpu_slot < len(self.gpu_devices):
                env["CUDA_VISIBLE_DEVICES"] = str(self.gpu_devices[gpu_slot])

        proc = subprocess.Popen(
            cmd,
            stdout=log_f,
            stderr=log_f,
            cwd=os.getcwd(),
            env=env,
        )

        if not self._wait_server_ready(port, timeout_s=self.startup_timeout_s):
            self._terminate_process(proc)
            raise RuntimeError(f"llama RPC server failed to start on port {port}")

        return proc

    def _wait_server_ready(self, port: int, *, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                # Use the same handshake protocol as actual clients.
                conn = Client((self.host, port), authkey=self.authkey.encode())
                conn.close()
                return True
            except OSError:
                time.sleep(0.2)
        return False

    def _stop_server(self, s: dict) -> None:
        proc = s.get("proc")
        if not isinstance(proc, subprocess.Popen):
            return
        self._terminate_process(proc)

        slot = s.get("gpu_slot")
        if isinstance(slot, int):
            self._free_gpu_slot(slot)

    def _terminate_process(self, proc: subprocess.Popen) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.send_signal(signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
            return
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass

    def _allocate_gpu_slot(self) -> Optional[int]:
        if self.gpu_devices is None:
            return None
        if not self._gpu_free:
            return None
        return self._gpu_free.pop(0)

    def _free_gpu_slot(self, slot: int) -> None:
        if self.gpu_devices is None:
            return
        if slot in self._gpu_free:
            return
        self._gpu_free.append(slot)
        self._gpu_free.sort()
