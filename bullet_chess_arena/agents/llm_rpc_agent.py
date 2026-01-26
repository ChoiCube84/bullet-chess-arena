import chess
import numpy as np
import random
import re
import time
from typing import Optional, Tuple

from .base import Agent
from bullet_chess_arena.inference.llama_rpc import LlamaRPCClient, LlamaRPCConfig


class LlamaRPCChessAgent(Agent):
    def __init__(
        self,
        color: chess.Color,
        name: str,
        host: str = "127.0.0.1",
        port: int = 5555,
        authkey: str = "bullet-chess-arena",
        context_window: int = 4096,
        prompt_mode: str = "hybrid",
        prompt_style: str = "react",
    ):
        super().__init__(color, name)
        self.client = LlamaRPCClient(
            LlamaRPCConfig(host=host, port=port, authkey=authkey.encode())
        )
        self.prompt_mode = prompt_mode

        style = (prompt_style or "react").lower()
        self.prompt_style = style if style in {"react", "reflex"} else "react"

        self.context_window = context_window

    def think(
        self,
        board: chess.Board,
        time_limit: float,
        board_img: Optional[np.ndarray] = None,
    ) -> Tuple[str, str]:
        fen = board.fen()
        legal_moves = [m.uci() for m in board.legal_moves]

        prompt = self._construct_prompt(fen, legal_moves, time_limit)
        t0 = time.perf_counter()
        response_text, inference_s = self.client.complete_with_timing(
            prompt, max_tokens=64, temperature=0.1
        )
        wall_s = time.perf_counter() - t0

        credit = max(0.0, wall_s - float(inference_s))
        if credit > 0:
            self.last_latency_credit += credit

        response_text = response_text.strip()

        thought, move_uci = self._parse_response(response_text, legal_moves, board)
        if not move_uci:
            move_uci = random.choice(legal_moves) if legal_moves else "0000"
            thought += f" [Fallback - Raw: {response_text[:20]}...]"
        return thought, move_uci

    def _construct_prompt(
        self, fen: str, legal_moves: list[str], time_limit: float
    ) -> str:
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

        if self.prompt_mode == "fen":
            return f"""<|im_start|>system
You are a Chess Engine.
Time Remaining: {time_limit:.1f}s.

{constraints}

{output_format}

FEN: {fen}
Legal Moves: {legal_moves_str}
<|im_end|>
<|im_start|>user
Your move?
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

        board = chess.Board(fen)
        ascii_board = str(board)
        if self.prompt_mode == "ascii":
            return f"""<|im_start|>system
You are a Chess Engine.
Time Remaining: {time_limit:.1f}s.

{constraints}

{output_format}

Board:
{ascii_board}
Legal Moves: {legal_moves_str}
<|im_end|>
<|im_start|>user
Your move?
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

        # hybrid default
        return f"""<|im_start|>system
You are a Chess Engine.
Time Remaining: {time_limit:.1f}s.

{constraints}

{output_format}

FEN: {fen}
Board:
{ascii_board}
Legal Moves: {legal_moves_str}
<|im_end|>
<|im_start|>user
Your move?
<|im_end|>
<|im_start|>assistant
{assistant_prefix}"""

    def _parse_response(self, text, legal_moves, board=None):
        thought = text
        move_uci = None

        match = re.search(
            r"Action[:\s]*(?:\*\*)?([a-zA-Z0-9\-\+#=\s]+)(?:\*\*)?",
            text,
            re.IGNORECASE,
        )

        candidate_move = None
        if match:
            candidate_move = match.group(1).strip()
            thought = text[: match.start()].strip()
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
