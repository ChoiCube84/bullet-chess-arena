from __future__ import annotations

import socket
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

from bullet_chess_arena.server import ManagedServer, ServerSpec


def free_loopback_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class ManagedServerTests(unittest.TestCase):
    def test_starts_waits_for_and_stops_process_group(self):
        port = free_loopback_port()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = ServerSpec(
                name="fake-model-server",
                command=(
                    sys.executable,
                    "-m",
                    "http.server",
                    str(port),
                    "--bind",
                    "127.0.0.1",
                    "--directory",
                    str(root),
                ),
                endpoint=f"http://127.0.0.1:{port}",
                gpu_devices=(),
                health_path="/",
                startup_timeout_seconds=5.0,
                shutdown_timeout_seconds=2.0,
                log_path=root / "server.log",
            )
            server = ManagedServer(spec)
            with server:
                process = server.process
                self.assertIsNotNone(process)
                with urllib.request.urlopen(spec.health_url, timeout=1.0) as response:
                    self.assertEqual(response.status, 200)
            assert process is not None
            self.assertIsNotNone(process.poll())

    def test_rejects_remote_or_three_gpu_server(self):
        with self.assertRaises(ValueError):
            ServerSpec(
                name="remote",
                command=("server",),
                endpoint="http://example.com:8000/v1",
                gpu_devices=(0,),
            )
        with self.assertRaises(ValueError):
            ServerSpec(
                name="too-large",
                command=("server",),
                endpoint="http://127.0.0.1:8000/v1",
                gpu_devices=(0, 1, 2),
            )


if __name__ == "__main__":
    unittest.main()
