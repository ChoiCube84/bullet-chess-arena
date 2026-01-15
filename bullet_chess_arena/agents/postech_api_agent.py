import chess
import json
import urllib.request
import urllib.error
import os
import random
import re
import numpy as np
from .base import Agent
import ast


class PostechAPIAgent(Agent):
    """
    Agent that connects to the Postech GenAI API (Gemini wrapper).
    Requires POSTECH_API_KEY environment variable.
    """

    def __init__(self, color: chess.Color, name: str, api_key: str = None):
        super().__init__(color, name)

        # Resolve API Key
        self.api_key = api_key or os.environ.get("POSTECH_API_KEY") or ""
        if not self.api_key:
            raise ValueError(
                "API Key is missing. Please set POSTECH_API_KEY environment variable "
                "or pass it to the constructor."
            )

        self.api_url = "https://genai.postech.ac.kr/agent/api/a2/gemini"

    def think(
        self, board: chess.Board, time_limit: float, board_img: np.ndarray = None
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
            # Fallback if API fails
            print(f"[{self.name}] API Error: {e}")
            return f"API Error: {e}", (
                random.choice(legal_moves) if legal_moves else "0000"
            )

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

        with urllib.request.urlopen(req, timeout=30) as response:
            if response.status != 200:
                raise RuntimeError(f"API Request failed with status {response.status}")

            result = json.loads(response.read().decode("utf-8"))

            # The API seems to return a structure like {'replies': 'string content'}
            # or sometimes just the content based on the user's report.
            # We must be flexible.

            if isinstance(result, str):
                # Sometimes APIs double-encode JSON strings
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
                    # Common wrapper format in some agent APIs
                    return str(result["replies"])
                elif "message" in result:
                    # Standard format from docs
                    msg = result["message"]
                    if isinstance(msg, dict) and "content" in msg:
                        return str(msg["content"])
                    return str(msg)

            # Fallback: dump everything
            return str(result)

    def _construct_prompt(self, fen, legal_moves, time_limit, time_status):
        legal_moves_str = ", ".join(legal_moves)

        # Optimized prompt for high-end models (Gemini/GPT-4 class)
        return f"""
You are a Chess Grandmaster playing a Bullet game (1 minute control).
Time Remaining: {time_limit:.1f}s ({time_status}).

Current FEN: {fen}
Legal Moves: {legal_moves_str}

Your Goal: Win the game.
Instructions:
1. Analyze the position briefly (1 sentence) IN ENGLISH.
2. Select the best move from the Legal Moves list.
3. Output strictly in this format:
Thought: [Reasoning]
Action: [UCI Move]

Example:
Thought: White's king is exposed, I can attack with the knight.
Action: e5f3
"""

    def _parse_response(self, text, legal_moves, board=None):
        thought = text
        move_uci = None

        # Pre-cleaning: The API might return Python dict string representation
        # e.g., "{'replies': '...content...'}"
        try:
            # If the text looks like a python dict representation, try to extract the inner string
            if text.strip().startswith("{") and "replies" in text:
                # Use ast.literal_eval for safe evaluation of python-like dict strings
                parsed = ast.literal_eval(text)
                if isinstance(parsed, dict) and "replies" in parsed:
                    text = str(parsed["replies"])
                    thought = text
        except:
            pass  # Not a dict string, proceed as normal text

        # Regex for "Action: move" (Improved to handle optional colon and newlines)
        # Matches: "Action: e2e4", "Action e2e4", "Action\ne2e4", "Action:e2e4"
        match = re.search(r"Action[:\s]*([a-zA-Z0-9\-\+#]+)", text, re.IGNORECASE)

        candidate_move = None
        if match:
            candidate_move = match.group(1).strip()
            thought = text[: match.start()].strip()
        else:
            # Heuristic: Check if the WHOLE text is just a move
            clean_text = text.strip()
            if clean_text in legal_moves:
                candidate_move = clean_text
            else:
                # Last word heuristic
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

            # Strict UCI
            if clean_candidate.lower() in legal_moves:
                move_uci = clean_candidate.lower()
            elif board:
                # SAN parsing
                try:
                    move = board.parse_san(candidate_move)
                    move_uci = move.uci()
                except ValueError:
                    pass

        return thought, move_uci
