from __future__ import annotations

import argparse
import json
import os
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Client, Listener
from typing import Any, Optional


@dataclass(frozen=True)
class LlamaRPCConfig:
    host: str = "127.0.0.1"
    port: int = 5555
    authkey: bytes = b"bullet-chess-arena"


class LlamaRPCClient:
    def __init__(self, cfg: LlamaRPCConfig):
        self.cfg = cfg

    def complete(
        self, prompt: str, *, max_tokens: int = 64, temperature: float = 0.1
    ) -> str:
        conn = Client((self.cfg.host, self.cfg.port), authkey=self.cfg.authkey)
        try:
            conn.send(
                {
                    "type": "complete",
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                }
            )
            resp = conn.recv()
        finally:
            conn.close()

        if not isinstance(resp, dict) or "text" not in resp:
            raise RuntimeError(f"Bad response from server: {resp!r}")
        return str(resp["text"])

    def complete_with_timing(
        self, prompt: str, *, max_tokens: int = 64, temperature: float = 0.1
    ) -> tuple[str, float]:
        conn = Client((self.cfg.host, self.cfg.port), authkey=self.cfg.authkey)
        try:
            conn.send(
                {
                    "type": "complete",
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "with_timing": True,
                }
            )
            resp = conn.recv()
        finally:
            conn.close()

        if not isinstance(resp, dict) or "text" not in resp:
            raise RuntimeError(f"Bad response from server: {resp!r}")
        return str(resp["text"]), float(resp.get("inference_s", 0.0))

    def chat_with_timing(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.1,
    ) -> tuple[str, float]:
        conn = Client((self.cfg.host, self.cfg.port), authkey=self.cfg.authkey)
        try:
            conn.send(
                {
                    "type": "chat",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "with_timing": True,
                }
            )
            resp = conn.recv()
        finally:
            conn.close()

        if not isinstance(resp, dict) or "text" not in resp:
            raise RuntimeError(f"Bad response from server: {resp!r}")
        return str(resp["text"]), float(resp.get("inference_s", 0.0))


def serve(
    *,
    cfg: LlamaRPCConfig,
    model_path: str,
    n_ctx: int = 4096,
    n_gpu_layers: int = -1,
    mmproj_path: Optional[str] = None,
    chat_handler: Optional[str] = None,
):
    try:
        from llama_cpp import Llama
    except ImportError as e:
        raise RuntimeError("llama-cpp-python is not installed") from e

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    llama_kwargs: dict[str, Any] = {
        "model_path": model_path,
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "verbose": False,
    }
    if mmproj_path:
        if not os.path.exists(mmproj_path):
            raise FileNotFoundError(mmproj_path)

        # Vision models require a chat handler (llava/qwen-vl) in llama-cpp-python.
        handler = (chat_handler or "auto").lower()
        if handler == "auto":
            handler = "qwen25vl" if "qwen" in model_path.lower() else "llava15"

        try:
            from llama_cpp.llama_chat_format import (
                Llava15ChatHandler,
                Qwen25VLChatHandler,
            )
        except Exception as e:
            raise RuntimeError("llama-cpp-python chat handlers not available") from e

        if handler == "qwen25vl":
            chat_handler_obj = Qwen25VLChatHandler(clip_model_path=mmproj_path)
        elif handler == "llava15":
            chat_handler_obj = Llava15ChatHandler(clip_model_path=mmproj_path)
        else:
            raise ValueError(f"Unknown chat handler: {handler}")

        llama_kwargs["chat_handler"] = chat_handler_obj

    llm = Llama(**llama_kwargs)

    lock = threading.Lock()
    listener = Listener((cfg.host, cfg.port), authkey=cfg.authkey)
    try:
        while True:
            try:
                conn = listener.accept()
            except EOFError:
                # Bad/partial handshake (e.g. raw TCP probe). Ignore and continue.
                continue
            try:
                req = conn.recv()
                if not isinstance(req, dict):
                    conn.send({"error": "bad_request"})
                    continue

                req_type = req.get("type")
                with_timing = bool(req.get("with_timing"))

                if req_type == "complete":
                    prompt = str(req.get("prompt", ""))
                    max_tokens = int(req.get("max_tokens", 64))
                    temperature = float(req.get("temperature", 0.1))

                    # Measure inference time only (exclude queue/wait for model lock).
                    with lock:
                        t0 = time.perf_counter()
                        out: Any = llm.create_completion(
                            prompt,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            echo=False,
                            stop=["\n\n", "<|im_end|>"],
                            stream=False,
                        )
                        t1 = time.perf_counter()

                    out_dict = out if isinstance(out, dict) else next(iter(out))
                    text = out_dict["choices"][0]["text"]

                    resp = {"text": text}
                    if with_timing:
                        resp["inference_s"] = t1 - t0
                    conn.send(resp)
                    continue

                if req_type == "chat":
                    messages = req.get("messages")
                    if not isinstance(messages, list):
                        conn.send({"error": "bad_messages"})
                        continue

                    max_tokens = int(req.get("max_tokens", 128))
                    temperature = float(req.get("temperature", 0.1))

                    # Measure inference time only (exclude queue/wait for model lock).
                    with lock:
                        t0 = time.perf_counter()
                        out = llm.create_chat_completion(
                            messages=messages,
                            max_tokens=max_tokens,
                            temperature=temperature,
                        )
                        t1 = time.perf_counter()

                    out_dict = out if isinstance(out, dict) else next(iter(out))
                    text = out_dict["choices"][0]["message"]["content"]
                    resp = {"text": text}
                    if with_timing:
                        resp["inference_s"] = t1 - t0
                    conn.send(resp)
                    continue

                conn.send({"error": "unsupported"})
            except EOFError:
                pass
            except Exception as e:
                conn.send({"error": str(e)})
            finally:
                conn.close()
    finally:
        listener.close()


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description="llama.cpp RPC server")
    p.add_argument("--model", required=True, help="Path to GGUF model")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--authkey", default="bullet-chess-arena")
    p.add_argument("--n-ctx", type=int, default=4096)
    p.add_argument("--n-gpu-layers", type=int, default=-1)
    p.add_argument("--mmproj", default=None)
    p.add_argument(
        "--chat-handler",
        default=None,
        choices=["auto", "llava15", "qwen25vl"],
        help="Chat handler for mmproj vision models",
    )
    args = p.parse_args(argv)

    cfg = LlamaRPCConfig(host=args.host, port=args.port, authkey=args.authkey.encode())
    serve(
        cfg=cfg,
        model_path=args.model,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        mmproj_path=args.mmproj,
        chat_handler=args.chat_handler,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
