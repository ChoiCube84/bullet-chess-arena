import gymnasium as gym
import chess
import time
import json
import gym_bullet_chess
from gym_bullet_chess.wrappers import RealTimeClock
from .agents.base import Agent
from typing import Callable, Optional


class Arena:
    def __init__(
        self,
        white_agent: Agent,
        black_agent: Agent,
        render_mode=None,
        capture_visual=False,
        time_limit=60.0,
        increment=0.0,
        verbose: bool = True,
        on_update: Optional[Callable[[dict], None]] = None,
    ):
        self.white_agent = white_agent
        self.black_agent = black_agent
        self.render_mode = render_mode
        self.capture_visual = capture_visual
        self.time_limit = time_limit
        self.increment = increment
        self.verbose = verbose
        self.on_update = on_update
        self.transcript = []
        self.match_result = {}

    def run_match(self):
        # Validate time to prevent ZeroDivisionError
        if self.time_limit <= 0:
            raise ValueError("Time limit must be positive.")

        env = gym.make(
            "BulletChess-v0",
            render_mode=self.render_mode,
            self_play=True,
            capture_visual=self.capture_visual,
            time_limit=self.time_limit,
            increment=self.increment,
        )

        # We manually manage timing to avoid "Rendering Tax"
        # So we do NOT use RealTimeClock here, but pass elapsed time to step() manually.

        obs, info = env.reset()
        board = chess.Board()

        done = False
        move_count = 0
        total_reward = 0.0

        # Limit moves to prevent infinite games
        MAX_MOVES = 150

        if self.verbose:
            print(f"=== MATCH START ===")
            print(f"White: {self.white_agent.name}")
            print(f"Black: {self.black_agent.name}")
            print(f"Time Control: {self.time_limit}s + {self.increment}s")
            print("===================")

        try:
            while not done and move_count < MAX_MOVES:
                move_count += 1
                is_white = board.turn == chess.WHITE
                current_agent = self.white_agent if is_white else self.black_agent

                # Denormalize time
                white_time = float(obs["state"][6] * self.time_limit)
                black_time = float(obs["state"][7] * self.time_limit)
                time_rem = white_time if is_white else black_time

                board_img = None
                if self.capture_visual and "board_img" in obs:
                    board_img = obs["board_img"]

                # --- Agent Think (Timed) ---
                think_start = time.perf_counter()
                thought, move_uci = current_agent.think(
                    board, time_rem, board_img=board_img
                )
                think_duration = time.perf_counter() - think_start

                # Deduct latency credit if applicable (e.g. API retries)
                if hasattr(current_agent, "last_latency_credit"):
                    credit = current_agent.last_latency_credit
                    if credit > 0:
                        if self.verbose:
                            print(
                                f"  -> Crediting {credit:.3f}s for API latency/retry."
                            )
                        think_duration -= credit
                        if think_duration < 0:
                            think_duration = 0.0
                    # Reset credit
                    current_agent.last_latency_credit = 0.0
                # ---------------------------

                if self.verbose:
                    print(
                        f"\nMove {move_count} ({'White' if is_white else 'Black'}): {move_uci}"
                    )
                    print(f"Time Left: {time_rem:.2f}s | Think: {think_duration:.3f}s")
                    print(f"Thought: {thought}")

                fen_before = board.fen()
                proposed_move_uci = move_uci

                # Move Validation & Application
                try:
                    move = chess.Move.from_uci(move_uci)
                    action_idx = move.from_square * 64 + move.to_square
                except (ValueError, TypeError):
                    if self.verbose:
                        print(f"CRITICAL: Invalid UCI '{move_uci}'. Playing Random.")
                    action_idx = env.action_space.sample()

                    # Fix State Desync: Decode the random action back to UCI
                    # The env handles the random action, but we need to know what it was
                    # to keep our local board in sync.
                    # HOWEVER: env.step(int) doesn't return the move played.
                    # We must rely on our local board logic or ask the env?
                    # Better strategy: Pick a random LEGAL move locally.

                    legal_moves = list(board.legal_moves)
                    if legal_moves:
                        import random

                        fallback_move = random.choice(legal_moves)
                        move_uci = fallback_move.uci()
                        action_idx = (
                            fallback_move.from_square * 64 + fallback_move.to_square
                        )
                        if self.verbose:
                            print(f"Fallback chosen: {move_uci}")
                    else:
                        # No legal moves? Game is over anyway.
                        action_idx = 0

                # Step Environment with manual timing
                # Pass tuple (action, time_elapsed) to be processed by env
                # NOTE: Without RealTimeClock wrapper, BulletChessEnv expects (action_idx, elapsed)
                # if we want to decrement the clock.

                obs, reward, terminated, truncated, info = env.step(
                    (action_idx, think_duration)
                )

                # Update local board (Critically important to use the move we actually sent)
                try:
                    board.push_uci(move_uci)
                except Exception as e:
                    if self.verbose:
                        print(f"Local Board Sync Error: {e}")
                    # If this fails, we are desynced.
                    # Try to resync from env if possible, but env doesn't return FEN.
                    # We rely on the fallback logic above being correct.

                if self.render_mode == "ansi" and self.verbose:
                    print(env.render())

                # Record transcript AFTER we finalize the move we actually played.
                entry = {
                    "move_number": move_count,
                    "color": "White" if is_white else "Black",
                    "agent": current_agent.name,
                    "fen": fen_before,
                    "time_remaining": time_rem,
                    "action": move_uci,
                    "thought": thought,
                    "duration": think_duration,
                }
                entry["fen_after"] = board.fen()
                if proposed_move_uci != move_uci:
                    entry["proposed_action"] = proposed_move_uci
                self.transcript.append(entry)

                if self.on_update is not None:
                    try:
                        self.on_update(
                            {
                                "type": "move",
                                "move_number": move_count,
                                "is_white": is_white,
                                "agent": current_agent.name,
                                "action": move_uci,
                                "time_remaining": time_rem,
                                "think_duration": think_duration,
                                "fen_before": fen_before,
                                "fen_after": entry["fen_after"],
                            }
                        )
                    except Exception:
                        pass

                done = terminated or truncated
                total_reward += reward

            # Check for adjudication if max moves reached
            if move_count >= MAX_MOVES and not done:
                if self.verbose:
                    print(f"\n=== ADJUDICATION: Draw by {MAX_MOVES} move rule ===")
                total_reward = 0.5  # Draw
                info = {"result": "1/2-1/2", "reason": "adjudication_max_moves"}
                done = True

            # Normalize result string for downstream consumers (tournament/Elo).
            # gym-bullet-chess sometimes sets only a reason (e.g. timeout) without a PGN-style
            # result. Rewards are from White's perspective.
            result = info.get("result")
            if not result or result in {"Unknown", "*"}:
                if total_reward > 0:
                    info["result"] = "1-0"
                elif total_reward < 0:
                    info["result"] = "0-1"
                else:
                    info["result"] = "1/2-1/2"

            if self.verbose:
                print(f"\n=== GAME OVER ===")
                print(f"Result: {info.get('result', 'Unknown')}")
                print(f"Reason: {info.get('reason', 'Unknown')}")
                print(f"Final Reward (White perspective): {total_reward}")

            self.match_result = info

            if self.on_update is not None:
                try:
                    self.on_update(
                        {
                            "type": "end",
                            "moves": move_count,
                            "result": info.get("result", "Unknown"),
                            "reason": info.get("reason", "Unknown"),
                            "total_reward": total_reward,
                        }
                    )
                except Exception:
                    pass

        finally:
            env.close()
            if self.verbose:
                print("Environment closed.")

        return self.transcript

    def save_transcript(self, filename="match_transcript.json", verbose: bool = True):
        with open(filename, "w") as f:
            json.dump(self.transcript, f, indent=2)
        if verbose:
            print(f"Transcript saved to {filename}")
