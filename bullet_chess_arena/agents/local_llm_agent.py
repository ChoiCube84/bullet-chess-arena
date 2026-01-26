import chess
import re
import random
import os
import numpy as np
from typing import Any, Optional, Tuple

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None

from .base import Agent


class LocalLLMAgent(Agent):
    def __init__(
        self,
        color: chess.Color,
        name: str,
        model_path: str,
        context_window: int = 4096,
        prompt_mode: str = "hybrid",
        prompt_style: str = "react",
    ):
        super().__init__(color, name)

        self.prompt_mode = prompt_mode

        style = (prompt_style or "react").lower()
        self.prompt_style = style if style in {"react", "reflex"} else "react"

        if Llama is None:
            raise ImportError("llama-cpp-python is not installed.")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        print(f"[{name}] Loading model from {model_path}...")
        try:
            self.llm = Llama(
                model_path=model_path,
                n_ctx=context_window,
                n_gpu_layers=-1,
                verbose=False,
            )
            print(f"[{name}] Model loaded (GPU).")
        except Exception as e:
            print(f"[{name}] GPU Init failed: {e}. Falling back to CPU.")
            self.llm = Llama(model_path=model_path, n_ctx=context_window, verbose=False)

    def think(
        self,
        board: chess.Board,
        time_limit: float,
        board_img: Optional[np.ndarray] = None,
    ) -> Tuple[str, str]:
        fen = board.fen()
        legal_moves = [m.uci() for m in board.legal_moves]

        time_status = "plenty of time"
        if time_limit < 10:
            time_status = "CRITICAL TIME PRESSURE! Move instantly!"
        elif time_limit < 30:
            time_status = "low on time, play simple moves."

        prompt = self._construct_prompt(fen, legal_moves, time_limit, time_status)

        output: Any = self.llm.create_completion(
            prompt,
            max_tokens=64,
            stop=["\n\n", "<|im_end|>", "User:"],
            echo=False,
            temperature=0.1,
            stream=False,
        )

        # llama-cpp-python typing may return an iterator type; handle both.
        if not isinstance(output, dict):
            output = next(iter(output))

        response_text = output["choices"][0]["text"].strip()
        thought, move_uci = self._parse_response(response_text, legal_moves, board)

        if not move_uci:
            move_uci = random.choice(legal_moves) if legal_moves else "0000"
            thought += f" [Fallback - Raw: {response_text[:20]}...]"

        return thought, move_uci

    def cleanup(self):
        """Clean up memory resources."""
        if hasattr(self, "llm"):
            del self.llm
            import gc

            gc.collect()

    def _construct_prompt(self, fen, legal_moves, time_limit, time_status):
        legal_moves_str = ", ".join(legal_moves)

        constraints = """Output rules (STRICT):
- No markdown, no bullets, no headings, no code blocks.
- No extra commentary.
- If promotion, use 5-char UCI with lowercase piece (e.g. a7a8q). Never use '='.
"""

        if self.prompt_style == "reflex":
            output_format = "Output exactly one line: Action: <uci>"
            assistant_prefix = "Action:"
        else:
            output_format = (
                "Output exactly two lines:\nThought: <max 12 words>\nAction: <uci>"
            )
            assistant_prefix = "Thought:"

        # Base templates for different modes
        if self.prompt_mode == "fen":
            # FEN Only
            return f"""<|im_start|>system
You are a Chess Engine.
{constraints}

{output_format}

FEN: {fen}
Legal Moves: {legal_moves_str}
Goal: Win.
<|im_end|>
<|im_start|>user
Your move?
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

        elif self.prompt_mode == "ascii":
            # ASCII Only (requires board object, but this method only gets fen string.
            # I will re-create board from fen here as I did in API agent)
            board = chess.Board(fen)
            ascii_board = str(board)
            return f"""<|im_start|>system
You are a Chess Engine.
{constraints}

{output_format}

Board:
{ascii_board}
Legal Moves: {legal_moves_str}
Goal: Win.
<|im_end|>
<|im_start|>user
Your move?
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

        elif self.prompt_mode == "hybrid":
            # Hybrid (FEN + ASCII) - Default
            board = chess.Board(fen)
            ascii_board = str(board)
            return f"""<|im_start|>system
You are a Chess Engine.
{constraints}

{output_format}

FEN: {fen}
Board:
{ascii_board}
Legal Moves: {legal_moves_str}
Goal: Win.
<|im_end|>
<|im_start|>user
Your move?
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

        else:
            # Legacy/Default "ReAct" style
            return f"""<|im_start|>system
You are a Chess Grandmaster engine playing Bullet Chess (1 min).
Time Remaining: {time_limit:.1f}s ({time_status}).

Your Goal: Win the game.

{constraints}

Rules:
1. Choose ONE move from the Legal Moves list.
2. {output_format}

Legal Moves: {legal_moves_str}

Example:
Thought: Control the center.
Action: e2e4
<|im_end|>
<|im_start|>user
FEN: {fen}
Play your move.
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

    def _parse_response(self, text, legal_moves, board=None):
        thought = text
        move_uci = None

        # Robust Regex:
        # 1. Action[:\s]* -> Matches "Action:" or "Action " or "Action"
        # 2. (?: \*\*)? -> Matches optional bold start "**"
        # 3. ([a-zA-Z0-9\-\+#=\s]+) -> Capture group allowing hyphen, plus, hash, equals (promo), and internal spaces
        # 4. (?: \*\*)? -> Matches optional bold end "**"
        match = re.search(
            r"Action[:\s]*(?:\*\*)?([a-zA-Z0-9\-\+#=\s]+)(?:\*\*)?", text, re.IGNORECASE
        )

        candidate_move = None
        if match:
            candidate_move = match.group(1).strip()
            thought = text[: match.start()].strip()
        else:
            words = text.split()
            if words:
                candidate_move = words[-1].strip(".,*`'\"")
                thought = text

        if candidate_move:
            # Clean up: remove spaces, hyphens, x, +, #
            clean_candidate = (
                candidate_move.replace("-", "")
                .replace(" ", "")
                .replace("x", "")
                .replace("+", "")
                .replace("#", "")
            )

            # Handle equality sign for promotion (e.g. e7e8=q -> e7e8q)
            clean_candidate = clean_candidate.replace("=", "")

            if clean_candidate.lower() in legal_moves:
                move_uci = clean_candidate.lower()
            elif board:
                try:
                    move = board.parse_san(candidate_move)
                    move_uci = move.uci()
                except ValueError:
                    move_uci = None

        return thought, move_uci
