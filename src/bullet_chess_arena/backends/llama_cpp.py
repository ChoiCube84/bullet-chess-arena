from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bullet_chess_arena.backends.base import (
    GenerationRequest,
    GenerationResponse,
)


@dataclass(slots=True)
class LlamaCppBackend:
    """In-process GGUF backend with an explicit two-GPU ceiling."""

    model_path: str
    context_size: int = 8192
    gpu_layers: int = -1
    tensor_split: tuple[float, ...] = ()
    chat_format: str | None = None
    verbose: bool = False
    _model: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.model_path:
            raise ValueError("model_path must not be empty")
        if self.context_size <= 0:
            raise ValueError("context_size must be positive")
        if len(self.tensor_split) > 2:
            raise ValueError("a model may use at most two GPUs")
        if any(value <= 0 for value in self.tensor_split):
            raise ValueError("tensor_split values must be positive")

        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ImportError(
                "llama-cpp-python is required for the llama_cpp backend"
            ) from exc

        kwargs: dict[str, Any] = {
            "model_path": self.model_path,
            "n_ctx": self.context_size,
            "n_gpu_layers": self.gpu_layers,
            "verbose": self.verbose,
        }
        if self.tensor_split:
            kwargs["tensor_split"] = list(self.tensor_split)
        if self.chat_format:
            kwargs["chat_format"] = self.chat_format
        self._model = Llama(**kwargs)

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        if request.seed is not None:
            set_seed = getattr(self._model, "set_seed", None)
            if callable(set_seed):
                set_seed(request.seed)
        result = self._model.create_chat_completion(
            messages=[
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
            max_tokens=request.max_tokens,
            temperature=request.temperature,
            stop=list(request.stop) or None,
            stream=False,
        )
        if not isinstance(result, dict):
            raise RuntimeError("streaming llama.cpp responses are not supported")
        try:
            choice = result["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("llama.cpp returned an invalid response schema") from exc
        return GenerationResponse(
            text=str(content),
            finish_reason=choice.get("finish_reason"),
            usage=result.get("usage") or {},
            metadata={"backend": "llama_cpp"},
        )

    def close(self) -> None:
        model = getattr(self, "_model", None)
        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                close()
            self._model = None
