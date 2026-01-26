import chess
import re
import random
import base64
import numpy as np
import io
import os
from PIL import Image
from typing import Any, Optional, Tuple
from .base import Agent

try:
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Llava15ChatHandler, Qwen25VLChatHandler
except ImportError:
    Llama = None
    Llava15ChatHandler = None
    Qwen25VLChatHandler = None


class VLMAgent(Agent):
    def __init__(
        self,
        color: chess.Color,
        name: str,
        model_path: str,
        mmproj_path: str,
        context_window: int = 4096,
        prompt_style: str = "react",
    ):
        super().__init__(color, name)

        style = (prompt_style or "react").lower()
        self.prompt_style = style if style in {"react", "reflex"} else "react"

        if Llama is None:
            raise ImportError("llama-cpp-python is not installed.")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")
        if not os.path.exists(mmproj_path):
            raise FileNotFoundError(f"Projector file not found at {mmproj_path}")

        print(f"[{name}] Loading VLM from {model_path}...")

        if "qwen" in model_path.lower():
            print(f"[{name}] Detected Qwen2.5-VL. Using Qwen25VLChatHandler.")
            if Qwen25VLChatHandler:
                chat_handler = Qwen25VLChatHandler(clip_model_path=mmproj_path)
            else:
                raise ImportError("Qwen25VLChatHandler not available")
        else:
            print(f"[{name}] Defaulting to Llava15ChatHandler.")
            if Llava15ChatHandler:
                chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path)
            else:
                raise ImportError("Llava15ChatHandler not available")

        try:
            self.llm = Llama(
                model_path=model_path,
                chat_handler=chat_handler,
                n_ctx=context_window,
                n_gpu_layers=-1,
                verbose=False,
            )
            print(f"[{name}] VLM loaded (GPU).")
        except Exception as e:
            print(f"[{name}] GPU Init failed: {e}. Falling back to CPU.")
            self.llm = Llama(
                model_path=model_path,
                chat_handler=chat_handler,
                n_ctx=context_window,
                n_gpu_layers=0,
                verbose=False,
            )

    def cleanup(self):
        """Clean up memory resources."""
        if hasattr(self, "llm"):
            del self.llm
            import gc

            gc.collect()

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

        system_prompt = f"""You are a Chess Engine. You play Bullet Chess (1 min).
Remaining Time: {time_limit:.1f}s ({time_status}).
Analyze the image of the board and output your move.
Legal Moves: {', '.join(legal_moves)}
{constraints}

{output_format}
"""

        user_content = [
            {"type": "text", "text": "What is the best move in this position?"},
            {"type": "image_url", "image_url": {"url": data_uri}},
        ]

        output: Any = self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=128,
            temperature=0.1,
        )

        output_dict = output if isinstance(output, dict) else next(iter(output))
        response_text = output_dict["choices"][0]["message"]["content"]
        return self._parse_response(response_text, legal_moves, board)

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
            # Fallback 1: Last word heuristic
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
            # Handle equality sign for promotion
            clean_candidate = clean_candidate.replace("=", "")

            if clean_candidate.lower() in legal_moves:
                move_uci = clean_candidate.lower()
            elif board:
                # Fallback 2: SAN parsing via board
                try:
                    move = board.parse_san(candidate_move)
                    move_uci = move.uci()
                except ValueError:
                    move_uci = None

        if not move_uci:
            move_uci = random.choice(legal_moves) if legal_moves else "0000"
            thought += f" [Fallback (Parsed: {move_uci})]"

        return thought, move_uci
