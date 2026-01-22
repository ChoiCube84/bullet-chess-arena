import chess
import json
import urllib.request
import urllib.error
import os
import random
import re
import numpy as np
import time
from .base import Agent
import ast


class PostechAPIAgent(Agent):
    """
    Agent that connects to the Postech GenAI API (Gemini wrapper).
    Requires POSTECH_API_KEY environment variable.
    """

    def __init__(
        self,
        color: chess.Color,
        name: str,
        api_key: str = None,
        prompt_mode: str = "default",
        model_type: str = "gemini",
    ):
        super().__init__(color, name)

        self.prompt_mode = prompt_mode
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

    def cleanup(self):
        pass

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

        try:
            with urllib.request.urlopen(req, timeout=60) as response:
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
            # Track start of failure handling
            fail_start = time.time()

            # Handle the specific 15000ms timeout message often seen in the logs
            print(
                f"[{self.name}] API Gateway Timeout or Error: {e}. Retrying with ORIGINAL prompt..."
            )

            # Retry with SAME prompt as requested
            try:
                # Retry once
                with urllib.request.urlopen(req, timeout=60) as response:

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

                    # Calculate credit: Duration of this retry block
                    self.last_latency_credit = time.time() - fail_start

                    if isinstance(result, dict) and "replies" in result:
                        return str(result["replies"])
                    return str(result)
            except Exception as e2:
                # Re-raise the original error or the new one
                raise RuntimeError(f"API Failed after retry: {e2}") from e2

    def _construct_prompt(self, fen, legal_moves, time_limit, time_status):
        legal_moves_str = ", ".join(legal_moves)

        # Base Instructions
        base_instructions = """
Your Goal: Win the game.
Instructions:
1. Analyze the position briefly (1 sentence) IN ENGLISH.
2. Select the best move from the Legal Moves list.
3. Output strictly in this format:
Thought: [Reasoning]
Action: [UCI Move]
"""

        if self.prompt_mode == "fen":
            # FEN Only
            return f"""
You are a Chess Grandmaster.
Time Remaining: {time_limit:.1f}s ({time_status}).

FEN: {fen}
Legal Moves: {legal_moves_str}
{base_instructions}
"""
        elif self.prompt_mode == "ascii":
            # ASCII Only (Need board object, but we only have FEN here? No, 'think' has board)
            # Wait, _construct_prompt only gets strings. I need to pass board to _construct_prompt or generate ascii here.
            # I'll update think() to generate ascii and pass it, or just pass 'board' to _construct_prompt.
            # For now, I'll assume I can't easily get board here without changing signature.
            # Actually, I can re-create board from FEN.
            board = chess.Board(fen)
            return f"""
You are a Chess Grandmaster.
Time Remaining: {time_limit:.1f}s ({time_status}).

Board:
{board}
Legal Moves: {legal_moves_str}
{base_instructions}
"""
        elif self.prompt_mode == "hybrid":
            # FEN + ASCII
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
        else:
            # Default (original prompt)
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
            # Heuristic 1: Scan backwards for ANY valid UCI move
            # This is robust for chatty models that say "I recommend e2e4."
            tokens = re.split(r"[\s\n\.,;:\*]+", text)
            for token in reversed(tokens):
                clean = token.replace("-", "").replace("=", "").lower()
                # Check 4-5 char length first for speed
                if 4 <= len(clean) <= 5:
                    if clean in legal_moves:
                        candidate_move = clean
                        thought = text  # Can't easily split thought, so keep all
                        break

            # Fallback Heuristic 2: Last word check (legacy)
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
