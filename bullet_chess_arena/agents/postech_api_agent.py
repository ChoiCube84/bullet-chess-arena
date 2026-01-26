import chess
import json
import urllib.request
import urllib.error
import os
import random
import re
import numpy as np
import time
from typing import Optional
from .base import Agent
import ast
import threading


class PostechAPIAgent(Agent):
    """
    Agent that connects to the Postech GenAI API (Gemini wrapper).
    Requires POSTECH_API_KEY environment variable.
    """

    def __init__(
        self,
        color: chess.Color,
        name: str,
        api_key: Optional[str] = None,
        prompt_mode: str = "default",
        prompt_style: str = "react",
        model_type: str = "gemini",
    ):
        super().__init__(color, name)

        self.prompt_mode = prompt_mode

        style = (prompt_style or "react").lower()
        self.prompt_style = style if style in {"react", "reflex"} else "react"
        self.model_type = model_type.lower()

        # Resolve API Key
        self.api_key = api_key or os.environ.get("POSTECH_API_KEY") or ""
        if not self.api_key:
            raise ValueError(
                "API Key is missing. Please set POSTECH_API_KEY environment variable "
                "or pass it to the constructor."
            )

        if self.model_type == "gpt":
            self.api_url = "https://genai.postech.ac.kr/agent/api/a1/gpt"
        elif self.model_type == "claude":
            self.api_url = "https://genai.postech.ac.kr/agent/api/a3/claude"
        else:
            # Default to Gemini
            self.api_url = "https://genai.postech.ac.kr/agent/api/a2/gemini"

        # Limit concurrent in-flight requests per process to reduce gateway timeouts.
        # Configurable via env var POSTECH_API_MAX_IN_FLIGHT (default 2).
        max_in_flight = int(os.environ.get("POSTECH_API_MAX_IN_FLIGHT", "2"))
        if max_in_flight < 1:
            max_in_flight = 1
        self._sema = _get_postech_semaphore(max_in_flight)

    def cleanup(self):
        pass

    def think(
        self,
        board: chess.Board,
        time_limit: float,
        board_img: Optional[np.ndarray] = None,
    ) -> tuple[str, str]:
        fen = board.fen()
        legal_moves = [m.uci() for m in board.legal_moves]

        # Contextualize Time Pressure
        time_status = "plenty of time"
        if time_limit < 10:
            time_status = "CRITICAL TIME PRESSURE! Move instantly!"
        elif time_limit < 30:
            time_status = "low on time, play simple moves."

        # Construct Prompt (ReAct style)
        prompt = self._construct_prompt(fen, legal_moves, time_limit, time_status)

        # Call API
        try:
            response_text = self._call_api(prompt)
        except Exception as e:
            # Fallback if API fails completely
            print(f"[{self.name}] API Error: {e}")
            return f"API Error: {e}", (
                random.choice(legal_moves) if legal_moves else "0000"
            )

        # If we had to retry, _call_api handles it, but we need to track time *inside* _call_api
        # or structure it differently.
        # Actually, let's track credit inside _call_api where the exception happens.

        # Parse Response
        thought, move_uci = self._parse_response(response_text, legal_moves, board)

        if not move_uci:
            # Random fallback if parsing fails
            move_uci = random.choice(legal_moves) if legal_moves else "0000"
            thought += f" [Fallback - Raw: {response_text[:50]}...]"

        return thought, move_uci

    def _call_api(self, prompt: str) -> str:
        payload = {
            "message": prompt,
            "stream": False,
            # "files": [] # Optional based on spec
        }

        data = json.dumps(payload).encode("utf-8")

        req = urllib.request.Request(
            self.api_url,
            data=data,
            headers={"Content-Type": "application/json", "X-Api-Key": self.api_key},
            method="POST",
        )

        attempt_start = time.perf_counter()
        try:
            wait_start = time.perf_counter()
            self._sema.acquire()
            sema_wait_s = time.perf_counter() - wait_start
            if sema_wait_s > 0:
                self.last_latency_credit += sema_wait_s

            try:
                response_ctx = urllib.request.urlopen(req, timeout=60)
            finally:
                self._sema.release()

            with response_ctx as response:
                if response.status != 200:
                    raise RuntimeError(
                        f"API Request failed with status {response.status}"
                    )

                result = json.loads(response.read().decode("utf-8"))

                # Check for "replies" or "message" content
                if isinstance(result, str):
                    try:
                        nested = json.loads(result)
                        if isinstance(nested, dict):
                            result = nested
                        else:
                            return result
                    except:
                        return result

                if isinstance(result, dict):
                    if "replies" in result:
                        return str(result["replies"])
                    elif "message" in result:
                        msg = result["message"]
                        if isinstance(msg, dict) and "content" in msg:
                            return str(msg["content"])
                        return str(msg)

                return str(result)
        except (urllib.error.URLError, TimeoutError) as e:
            failed_attempt_s = time.perf_counter() - attempt_start

            # Handle the specific 15000ms timeout message often seen in the logs
            print(
                f"[{self.name}] API Gateway Timeout or Error: {e}. Retrying with ORIGINAL prompt..."
            )

            # Retry with SAME prompt as requested
            try:
                retry_start = time.perf_counter()
                # Retry once
                wait_start = time.perf_counter()
                self._sema.acquire()
                sema_wait_s = time.perf_counter() - wait_start
                if sema_wait_s > 0:
                    self.last_latency_credit += sema_wait_s

                try:
                    response_ctx = urllib.request.urlopen(req, timeout=60)
                finally:
                    self._sema.release()

                with response_ctx as response:

                    # Calculate duration of the retry (which is "wasted" time due to system error)
                    # We only credit the time spent handling the error and retrying.
                    # The original call time is still counted (as we don't know if it was model slowness or network)
                    # BUT wait, the user said "time gone due to API error is not the fault of model".
                    # If we retry, the total time seen by Arena is (Call 1 + Call 2).
                    # Call 1 was a failure. Call 2 was success.
                    # We should credit (Call 1 duration + Call 2 overhead).
                    # Since we can't measure Call 1 duration here (it's in the past), we use a heuristic or just track the retry time.
                    # Let's credit the time spent *in this except block* (the retry).
                    # This means the agent effectively pays for 1 call, not 2.

                    if response.status != 200:
                        raise RuntimeError(
                            f"API Request failed with status {response.status}"
                        )
                    result = json.loads(response.read().decode("utf-8"))

                    # Credit the failed attempt time so we don't double-penalize network/gateway issues.
                    # The successful retry time is still charged (it includes model latency).
                    self.last_latency_credit = failed_attempt_s
                    _ = retry_start  # used for debugging if needed

                    if isinstance(result, dict) and "replies" in result:
                        return str(result["replies"])
                    return str(result)
            except Exception as e2:
                # Re-raise the original error or the new one
                raise RuntimeError(f"API Failed after retry: {e2}") from e2

    def _construct_prompt(self, fen, legal_moves, time_limit, time_status):
        legal_moves_str = ", ".join(legal_moves)

        constraints = """Output rules (STRICT):
- No markdown, no bullets, no headings, no code blocks.
- No extra commentary.
- If promotion, use 5-char UCI with lowercase piece (e.g. a7a8q). Never use '='.
"""

        if self.prompt_style == "reflex":
            output_format = "Output exactly one line: Action: <uci>"
        else:
            # ReAct-style but kept short and deterministic.
            output_format = (
                "Output exactly two lines:\nThought: <max 12 words>\nAction: <uci>"
            )

        base_instructions = f"""Your Goal: Win the game.

{constraints}

Instructions:
1. Choose ONE move from the Legal Moves list.
2. {output_format}
"""

        if self.prompt_mode == "fen":
            return f"""
You are a Chess Grandmaster.
Time Remaining: {time_limit:.1f}s ({time_status}).

FEN: {fen}
Legal Moves: {legal_moves_str}
{base_instructions}
"""

        if self.prompt_mode == "ascii":
            board = chess.Board(fen)
            return f"""
You are a Chess Grandmaster.
Time Remaining: {time_limit:.1f}s ({time_status}).

Board:
{board}
Legal Moves: {legal_moves_str}
{base_instructions}
"""

        if self.prompt_mode == "hybrid":
            board = chess.Board(fen)
            return f"""
You are a Chess Grandmaster.
Time Remaining: {time_limit:.1f}s ({time_status}).

FEN: {fen}
Board:
{board}
Legal Moves: {legal_moves_str}
{base_instructions}
"""

        return f"""
You are a Chess Grandmaster playing a Bullet game (1 minute control).
Time Remaining: {time_limit:.1f}s ({time_status}).

Current FEN: {fen}
Legal Moves: {legal_moves_str}

{base_instructions}
"""

    def _parse_response(self, text, legal_moves, board=None):
        thought = text
        move_uci = None

        try:
            if text.strip().startswith("{") and "replies" in text:
                parsed = ast.literal_eval(text)
                if isinstance(parsed, dict) and "replies" in parsed:
                    text = str(parsed["replies"])
                    thought = text
        except Exception:
            pass

        match = re.search(r"Action[:\s]*([a-zA-Z0-9\-\+#]+)", text, re.IGNORECASE)

        candidate_move = None
        if match:
            candidate_move = match.group(1).strip()
            thought = text[: match.start()].strip()
        else:
            tokens = re.split(r"[\s\n\.,;:\*]+", text)
            for token in reversed(tokens):
                clean = token.replace("-", "").replace("=", "").lower()
                if 4 <= len(clean) <= 5 and clean in legal_moves:
                    candidate_move = clean
                    thought = text
                    break

            if not candidate_move:
                clean_text = text.strip()
                if clean_text in legal_moves:
                    candidate_move = clean_text
                else:
                    words = text.split()
                    if words:
                        candidate_move = words[-1].strip(".,*`'\"")

        if candidate_move:
            clean_candidate = (
                candidate_move.replace("-", "")
                .replace(" ", "")
                .replace("x", "")
                .replace("+", "")
                .replace("#", "")
            )

            if clean_candidate.lower() in legal_moves:
                move_uci = clean_candidate.lower()
            elif board:
                try:
                    move = board.parse_san(candidate_move)
                    move_uci = move.uci()
                except ValueError:
                    pass

        return thought, move_uci


_POSTECH_SEMA_LOCK = threading.Lock()
_POSTECH_SEMA: Optional[threading.Semaphore] = None


def _get_postech_semaphore(max_in_flight: int) -> threading.Semaphore:
    global _POSTECH_SEMA
    with _POSTECH_SEMA_LOCK:
        if _POSTECH_SEMA is None:
            _POSTECH_SEMA = threading.Semaphore(max_in_flight)
        return _POSTECH_SEMA
