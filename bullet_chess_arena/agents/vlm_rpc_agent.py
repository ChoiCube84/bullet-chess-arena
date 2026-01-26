import base64
import chess
import io
import numpy as np
import random
import time
from PIL import Image
from typing import Any, Optional, Tuple

from .base import Agent
from bullet_chess_arena.inference.llama_rpc import LlamaRPCClient, LlamaRPCConfig


class VLMRPCChessAgent(Agent):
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
        legal_moves = [m.uci() for m in board.legal_moves]
        if board_img is None:
            return "No image provided", (
                random.choice(legal_moves) if legal_moves else "0000"
            )

        pil_img = Image.fromarray(board_img.astype("uint8"), "RGB")
        buffered = io.BytesIO()
        pil_img.save(buffered, format="JPEG")
        img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        data_uri = f"data:image/jpeg;base64,{img_b64}"

        time_status = "plenty of time"
        if time_limit < 10:
            time_status = "CRITICAL TIME PRESSURE! Move instantly!"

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

        system_prompt = f"""You are a Chess Engine. You play Bullet Chess.
Remaining Time: {time_limit:.1f}s ({time_status}).
Analyze the image of the board and output your move.
Legal Moves: {', '.join(legal_moves)}
{constraints}

{output_format}
"""

        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": "What is the best move in this position?"},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        t0 = time.perf_counter()
        response_text, inference_s = self.client.chat_with_timing(
            messages, max_tokens=128, temperature=0.1
        )
        wall_s = time.perf_counter() - t0

        credit = max(0.0, wall_s - float(inference_s))
        if credit > 0:
            self.last_latency_credit += credit

        response_text = str(response_text)

        # Reuse parsing from local VLMAgent (kept minimal).
        import re

        thought = response_text
        move_uci = None
        match = re.search(
            r"Action[:\s]*(?:\*\*)?([a-zA-Z0-9\-\+#=\s]+)(?:\*\*)?",
            response_text,
            re.IGNORECASE,
        )

        candidate_move = None
        if match:
            candidate_move = match.group(1).strip()
            thought = response_text[: match.start()].strip()
        else:
            words = response_text.split()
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
            else:
                try:
                    move = board.parse_san(candidate_move)
                    move_uci = move.uci()
                except ValueError:
                    move_uci = None

        if not move_uci:
            move_uci = random.choice(legal_moves) if legal_moves else "0000"
            thought += f" [Fallback (Parsed: {move_uci})]"

        return thought, move_uci
