import chess
import chess.pgn
import numpy as np
import random
import time
from typing import Optional, Tuple

from .base import Agent
from bullet_chess_arena.inference.llama_rpc import LlamaRPCClient, LlamaRPCConfig


class ChessGPTRPCChessAgent(Agent):
    def __init__(
        self,
        color: chess.Color,
        name: str,
        host: str = "127.0.0.1",
        port: int = 5555,
        authkey: str = "bullet-chess-arena",
        prompt_style: str = "react",
    ):
        super().__init__(color, name)
        self.client = LlamaRPCClient(
            LlamaRPCConfig(host=host, port=port, authkey=authkey.encode())
        )

        style = (prompt_style or "react").lower()
        self.prompt_style = style if style in {"react", "reflex"} else "react"

    def think(
        self,
        board: chess.Board,
        time_limit: float,
        board_img: Optional[np.ndarray] = None,
    ) -> Tuple[str, str]:
        fen = board.fen()
        legal_moves = [m.uci() for m in board.legal_moves]
        legal_moves_str = ", ".join(legal_moves)

        time_status = "plenty of time"
        if time_limit < 10:
            time_status = "CRITICAL TIME PRESSURE! Move instantly!"
        elif time_limit < 30:
            time_status = "low on time, play simple moves."

        constraints = """Output rules (STRICT):
- No markdown, no bullets, no headings, no code blocks.
- No extra commentary.
- If promotion, use 5-char UCI with lowercase piece (e.g. a7a8q). Never use '='.
"""

        if self.prompt_style == "reflex":
            output_format = "Output exactly one line: Action: <uci>"
        else:
            output_format = (
                "Output exactly two lines:\nThought: <max 12 words>\nAction: <uci>"
            )

        pgn_block = self._get_pgn_string(board).strip()
        if pgn_block.endswith("*"):
            pgn_block = pgn_block[:-1].strip()
        if not pgn_block:
            pgn_block = "(game start)"

        prompt = f"""<human>: You are ChessGPT playing Bullet Chess.
Remaining Time: {time_limit:.1f}s ({time_status}).

{constraints}

Position:
FEN: {fen}
PGN: {pgn_block}

Legal Moves (UCI): {legal_moves_str}

{output_format}
<bot>:"""

        t0 = time.perf_counter()
        raw_text, inference_s = self.client.complete_with_timing(
            prompt, max_tokens=32, temperature=0.1
        )
        wall_s = time.perf_counter() - t0

        credit = max(0.0, wall_s - float(inference_s))
        if credit > 0:
            self.last_latency_credit += credit

        new_text = raw_text.strip()
        thought = new_text

        move_uci = None

        candidates: list[str] = []
        candidates.append(new_text)
        candidates.extend(new_text.replace(".", " ").split())

        for cand in candidates:
            if not cand:
                continue
            cand = cand.strip()
            if cand.lower().startswith("action"):
                parts = cand.split(":", 1)
                if len(parts) == 2:
                    cand = parts[1].strip()

            cand_norm = cand.replace("=", "").replace("-", "").strip().lower()
            if cand_norm in legal_moves:
                move_uci = cand_norm
                break

            try:
                move = board.parse_san(cand)
                move_uci = move.uci()
                break
            except ValueError:
                continue

        if not move_uci:
            move_uci = random.choice(legal_moves) if legal_moves else "0000"
            thought += " [Fallback]"

        return thought, move_uci

    def _get_pgn_string(self, board: chess.Board) -> str:
        game = chess.pgn.Game()
        node = game
        for move in board.move_stack:
            node = node.add_variation(move)
        exporter = chess.pgn.StringExporter(
            headers=False, variations=False, comments=False
        )
        return game.accept(exporter)
