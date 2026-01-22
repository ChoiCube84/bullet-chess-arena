import chess
import chess.pgn
import torch
import random
import os
import numpy as np
from typing import Optional, Tuple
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
    ):
        super().__init__(color, name)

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

            self.llm = Llama(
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
        # ChessGPT expects PGN string as context
        raw_pgn = self._get_pgn_string(board)
        pgn_str = raw_pgn.strip()

        # Strip result if present (e.g. "*")
        if pgn_str.endswith("*"):
            pgn_str = pgn_str[:-1].strip()

        print(f"DEBUG: raw_pgn={repr(raw_pgn)}, pgn_str={repr(pgn_str)}")

        # Prompt: Try standard conversation format for ChessGPT Chat
        # Often <human>: ... <bot>:
        if pgn_str:
            prompt = f"<human>: {pgn_str}\n<bot>:"
        else:
            # For the very first move, just prompt for the start of PGN
            # Chat format might confuse it if history is empty.
            # Trying a simple prompt that encourages a move.
            prompt = "1."

        # Log prompt for debugging
        print(f"[{self.name}] Prompt: '{prompt}'")

        # Generate
        output = self.llm.create_completion(
            prompt, max_tokens=10, stop=["\n", "<human>:"], echo=False, temperature=0.1
        )

        raw_text = output["choices"][0]["text"]
        print(f"[{self.name}] Raw Output: {repr(raw_text)}")

        new_text = raw_text.strip()
        thought = f"Prompt: '{prompt[-20:]}'... Generated: '{new_text}'"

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
