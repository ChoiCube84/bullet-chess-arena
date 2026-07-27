from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from ipaddress import ip_address
from urllib.parse import urlparse

from bullet_chess_arena.backends.base import (
    GenerationRequest,
    GenerationResponse,
)


def _is_loopback_host(host: str | None) -> bool:
    if host in {"localhost", "localhost.localdomain"}:
        return True
    if host is None:
        return False
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


@dataclass(slots=True)
class LocalChatBackend:
    """OpenAI-compatible chat endpoint intended for a local model server."""

    endpoint: str
    model: str
    timeout_seconds: float = 120.0
    allow_remote: bool = False

    def __post_init__(self) -> None:
        parsed = urlparse(self.endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("endpoint must be an absolute HTTP(S) URL")
        if not self.allow_remote and not _is_loopback_host(parsed.hostname):
            raise ValueError(
                "remote model endpoints are disabled; use a loopback endpoint "
                "or explicitly set allow_remote=true"
            )
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")

    @property
    def chat_completions_url(self) -> str:
        base = self.endpoint.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1"):
            return f"{base}/chat/completions"
        return f"{base}/v1/chat/completions"

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": message.role,
                    "content": (
                        list(message.content)
                        if isinstance(message.content, tuple)
                        else message.content
                    ),
                }
                for message in request.messages
            ],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "stream": False,
        }
        if request.stop:
            payload["stop"] = list(request.stop)
        if request.seed is not None:
            payload["seed"] = request.seed

        http_request = urllib.request.Request(
            self.chat_completions_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                http_request, timeout=self.timeout_seconds
            ) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"local model request failed: {exc}") from exc

        try:
            choice = body["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                "local model returned an invalid response schema"
            ) from exc

        return GenerationResponse(
            text=str(text),
            finish_reason=choice.get("finish_reason"),
            usage=body.get("usage") or {},
            metadata={"model": body.get("model", self.model)},
        )

    def close(self) -> None:
        return
