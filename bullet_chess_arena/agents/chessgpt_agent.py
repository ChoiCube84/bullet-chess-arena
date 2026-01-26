import chess
import chess.pgn
import random
import os
import numpy as np
from typing import Any, Optional, Tuple
from .base import Agent

try:
    from llama_cpp import Llama
except ImportError:
    Llama = None


class ChessGPTAgent(Agent):
    """
    Agent that uses a GGUF quantized version of ChessGPT (e.g. chessgpt-chat-v1.Q4_K.gguf).
    """

    def __init__(
        self,
        color: chess.Color,
        name: str,
        model_id: str = "models/chessgpt-chat-v1.Q4_K.gguf",
        device: str = "cpu",
        prompt_style: str = "react",
    ):
        super().__init__(color, name)

        style = (prompt_style or "react").lower()
        self.prompt_style = style if style in {"react", "reflex"} else "react"

        if Llama is None:
            raise ImportError(
                "llama-cpp-python is not installed. Run 'pip install llama-cpp-python'."
            )

        if not os.path.exists(model_id):
            # Try default path if exact path not found
            default_path = os.path.join("models", "chessgpt-chat-v1.Q4_K.gguf")
            if os.path.exists(default_path):
                model_id = default_path
            else:
                raise FileNotFoundError(
                    f"Model file not found at {model_id} or {default_path}"
                )

        print(f"[{name}] Loading ChessGPT GGUF from {model_id}...")

        try:
            # Set n_gpu_layers to 0 for CPU, or -1 if user assumes GPU but here we focus on CPU speedup via GGUF
            n_gpu = -1 if device == "cuda" else 0

            self.llm: Any = Llama(
                model_path=model_id,
                n_ctx=2048,  # Chess games can be long, but 2048 is usually enough for PGN
                n_gpu_layers=n_gpu,
                verbose=False,
            )
            print(f"[{name}] Model loaded.")
        except Exception as e:
            print(f"[{name}] Error loading model: {e}")
            raise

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

        # ChessGPT expects PGN string as context
        raw_pgn = self._get_pgn_string(board)
        pgn_str = raw_pgn.strip()

        # Strip result if present (e.g. "*")
        if pgn_str.endswith("*"):
            pgn_str = pgn_str[:-1].strip()

        if pgn_str:
            pgn_block = pgn_str
        else:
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

        # Generate
        output: Any = self.llm.create_completion(
            prompt,
            max_tokens=32,
            stop=["<human>:", "\n\n"],
            echo=False,
            temperature=0.1,
            stream=False,
        )

        output_dict = output if isinstance(output, dict) else next(iter(output))
        raw_text = output_dict["choices"][0]["text"]

        new_text = raw_text.strip()
        thought = new_text

        # Parse move
        move_uci = None

        # Cleanup
        clean_text = (
            new_text.replace("!", "")
            .replace("?", "")
            .replace("+", "")
            .replace("#", "")
            .strip()
        )

        # Parsing strategies
        candidates = [clean_text]
        # Sometimes it generates "15. e4" -> split by space or dot
        candidates.extend(clean_text.replace(".", " ").split())

        # New Strategy: Handle "1. e3" -> ["1", "e3"] -> "e3"
        # AND: "8. Qxc2" -> "Qxc2"
        # If clean_text is "8. Qxc2", clean_text.split(".") -> ['8', ' Qxc2']
        if "." in clean_text:
            parts = clean_text.split(".")
            # The part AFTER the dot is the move
            # e.g. "8. Qxc2" -> " Qxc2" -> "Qxc2"
            # e.g. "8." -> "" (Empty)
            last_part = parts[-1].strip()

            if last_part:
                # If there's content after the dot, that's our move
                candidates.append(last_part)
            elif len(parts) >= 2:
                # Case: "8." was the first token, but wait, clean_text is just ONE token (or line)
                # But if new_text was "8. Qxc2", clean_text is "8. Qxc2" (if space preserved?)
                # Actually, earlier I did: clean_text = new_text...replace...strip()
                # If output is " 8. Qxc2", clean_text is "8. Qxc2".
                pass

        # Also split by space to get individual tokens if multiple words
        # e.g. "8. Qxc2" -> ["8.", "Qxc2"]
        tokens = clean_text.split()
        for token in tokens:
            token = token.strip()
            if not token:
                continue

            # If token is "8.", ignore
            if token.endswith("."):
                continue

            # If token contains dot but has chars, e.g. "1.e4", split it
            if "." in token:
                subparts = token.split(".")
                if subparts[-1]:
                    candidates.append(subparts[-1])
            else:
                candidates.append(token)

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
            # Random fallback
            move_uci = (
                random.choice([m.uci() for m in board.legal_moves])
                if board.legal_moves
                else "0000"
            )
            thought += " [Fallback]"

        return thought, move_uci

    def cleanup(self):
        """Clean up memory resources."""
        if hasattr(self, "llm") and self.llm is not None:
            del self.llm
            self.llm = None
            import gc

            gc.collect()

    def _get_pgn_string(self, board: chess.Board) -> str:
        # Reconstruct PGN from move stack
        game = chess.pgn.Game()
        node = game

        for move in board.move_stack:
            node = node.add_variation(move)

        exporter = chess.pgn.StringExporter(
            headers=False, variations=False, comments=False
        )
        return game.accept(exporter)
