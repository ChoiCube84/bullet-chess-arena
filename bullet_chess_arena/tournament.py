import json
import os
import random
import time
import chess
import subprocess
from .elo import EloSystem
from .arena import Arena
from .agents.random_agent import RandomAgent
from .agents.local_llm_agent import LocalLLMAgent
from .agents.vlm_agent import VLMAgent
from .agents.postech_api_agent import PostechAPIAgent
from .agents.chessgpt_agent import ChessGPTAgent
from .utils.config import MODELS_DIR, MMPROJ_MODEL


class TournamentManager:
    def __init__(self, data_dir="data", reset_ratings=False):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self.ratings_file = os.path.join(data_dir, "ratings.json")
        self.history_file = os.path.join(data_dir, "history.jsonl")
        self.registry_file = "agents.json"

        # Reset ratings if requested
        if reset_ratings and os.path.exists(self.ratings_file):
            print("Resetting tournament ratings...")
            os.remove(self.ratings_file)
            # Optional: remove history too? Usually 'reset' implies clean slate.
            # But let's just reset current ratings as requested.

        self.elo = EloSystem()
        self.ratings = self.load_ratings()
        self.registry = self.load_registry()

        # When video recording is enabled for a league, queue video renders and
        # process them after games finish (game -> game -> ... -> video -> ...).
        self._pending_videos: list[dict[str, str]] = []

    def _queue_video_render(self, transcript_file: str, white: str, black: str) -> str:
        video_dir = os.path.join(self.data_dir, "videos")
        os.makedirs(video_dir, exist_ok=True)

        base = os.path.splitext(os.path.basename(transcript_file))[0]
        video_filename = f"{base}.mp4"
        video_path = os.path.join(video_dir, video_filename)

        self._pending_videos.append(
            {
                "transcript": transcript_file,
                "output": video_path,
                "white": white,
                "black": black,
            }
        )
        return video_path

    def render_pending_videos(self):
        if not self._pending_videos:
            return

        import sys

        total = len(self._pending_videos)
        print(f"\n=== RENDERING VIDEOS ({total}) ===")

        while self._pending_videos:
            job = self._pending_videos.pop(0)
            transcript = job["transcript"]
            output = job["output"]
            white = job.get("white", "?")
            black = job.get("black", "?")

            print(f"Rendering: {white} vs {black} -> {output}")
            try:
                subprocess.run(
                    [
                        sys.executable,
                        "replay_to_mp4.py",
                        transcript,
                        "--output",
                        output,
                    ],
                    check=True,
                    env=dict(os.environ, SDL_VIDEODRIVER="dummy"),
                )
            except Exception as e:
                print(f"Failed to generate video for {transcript}: {e}")

    def load_ratings(self):
        if os.path.exists(self.ratings_file):
            try:
                with open(self.ratings_file, "r") as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return {}
        return {}

    def load_registry(self):
        if os.path.exists(self.registry_file):
            with open(self.registry_file, "r") as f:
                return json.load(f)

        defaults = {
            "RandomBot": {"type": "random"},
            "Gemini-Pro-3": {
                "type": "api",
                "api_key_env": "POSTECH_API_KEY",
                "model_type": "gemini",
            },
            "GPT-5.1": {
                "type": "api",
                "api_key_env": "POSTECH_API_KEY",
                "model_type": "gpt",
            },
            "Sonnet-4.5": {
                "type": "api",
                "api_key_env": "POSTECH_API_KEY",
                "model_type": "claude",
            },
        }
        with open(self.registry_file, "w") as f:
            json.dump(defaults, f, indent=2)
        return defaults

    def save_ratings(self):
        with open(self.ratings_file, "w") as f:
            json.dump(self.ratings, f, indent=2)

    def log_match(self, white, black, result, transcript_file):
        record = {
            "timestamp": time.time(),
            "white": white,
            "black": black,
            "result": result,
            "transcript": transcript_file,
        }
        with open(self.history_file, "a") as f:
            f.write(json.dumps(record) + "\n")

    def get_agent_rating(self, name):
        if name not in self.ratings:
            self.ratings[name] = {
                "elo": 1200.0,
                "games": 0,
                "wins": 0,
                "losses": 0,
                "draws": 0,
            }
        return self.ratings[name]["elo"]

    def create_agent(self, name, color):
        config = self.registry.get(name)
        if not config:
            raise ValueError(f"Agent {name} not found in registry.")

        atype = config.get("type")

        if atype == "random":
            return RandomAgent(color, name)

        elif atype == "api":
            api_key = os.environ.get(config.get("api_key_env", "POSTECH_API_KEY")) or ""
            model_type = config.get("model_type", "gemini")
            return PostechAPIAgent(color, name, api_key=api_key, model_type=model_type)

        elif atype == "llm":
            path = config.get("path") or os.path.join(
                MODELS_DIR, config.get("model", "")
            )
            ctx = int(config.get("context_window", 2048))
            # Read prompt_mode from config, default to "hybrid"
            mode = config.get("prompt_mode", "hybrid")
            return LocalLLMAgent(
                color, name, model_path=path, context_window=ctx, prompt_mode=mode
            )

        elif atype == "vlm":
            path = config.get("path") or os.path.join(
                MODELS_DIR, config.get("model", "")
            )
            proj = config.get("mmproj") or os.path.join(
                MODELS_DIR, config.get("mmproj_model", "mmproj-model-f16.gguf")
            )
            ctx = int(config.get("context_window", 2048))
            return VLMAgent(
                color, name, model_path=path, mmproj_path=proj, context_window=ctx
            )

        elif atype == "chessgpt":
            model_id = config.get("model_id", "Waterhorse/chessgpt-chat-v1")
            device = config.get("device", "cuda")
            return ChessGPTAgent(color, name, model_id=model_id, device=device)

        raise ValueError(f"Unknown agent type: {atype}")

    def update_stats(self, name, score, new_elo):
        stats = self.ratings[name]
        stats["elo"] = new_elo
        stats["games"] += 1
        if score == 1.0:
            stats["wins"] += 1
        elif score == 0.0:
            stats["losses"] += 1
        else:
            stats["draws"] += 1

    def run_league(self, time_limit=60.0, rounds=1, video=False):
        """
        Runs a round-robin league where every agent plays every other agent.
        rounds: Number of times each pair plays (one as white, one as black per round).
        """
        agents = list(self.registry.keys())
        if len(agents) < 2:
            print("Not enough agents for a league.")
            return

        import itertools

        pairs = list(itertools.combinations(agents, 2))

        print(
            f"Starting League: {len(agents)} agents, {len(pairs)} pairs, {rounds} rounds."
        )
        print(f"Total matches to play: {len(pairs) * 2 * rounds}")

        # New league run => reset pending list.
        self._pending_videos = []

        for r in range(rounds):
            print(f"\n=== League Round {r+1}/{rounds} ===")

            # Shuffle pairs for variety
            random.shuffle(pairs)

            for agent_a, agent_b in pairs:
                # Game 1: A vs B
                self.run_match(agent_a, agent_b, time_limit, record_video=video)
                time.sleep(1)

                # Game 2: B vs A
                self.run_match(agent_b, agent_a, time_limit, record_video=video)
                time.sleep(1)

                # Show intermediate standings
                self.print_leaderboard()

        if video:
            self.render_pending_videos()

    def run_match(
        self, agent_a_name, agent_b_name, time_limit=60.0, record_video=False
    ):
        print(f"--- Match: {agent_a_name} (White) vs {agent_b_name} (Black) ---")

        white = None
        black = None

        try:
            # Create agents fresh for each match to manage memory
            try:
                white = self.create_agent(agent_a_name, chess.WHITE)
                black = self.create_agent(agent_b_name, chess.BLACK)
            except Exception as e:
                print(f"Error creating agents: {e}")
                return

            is_vlm = "vlm" in [
                self.registry[agent_a_name]["type"],
                self.registry[agent_b_name]["type"],
            ]

            try:
                arena = Arena(
                    white_agent=white,
                    black_agent=black,
                    time_limit=time_limit,
                    increment=0.0,
                    capture_visual=is_vlm,
                )

                transcript = arena.run_match()

                result_str = arena.match_result.get("result", "*")

                score_white = 0.5
                if result_str == "1-0":
                    score_white = 1.0
                elif result_str == "0-1":
                    score_white = 0.0

                rating_a = self.get_agent_rating(agent_a_name)
                rating_b = self.get_agent_rating(agent_b_name)

                new_a, new_b = self.elo.calculate_new_ratings(
                    rating_a, rating_b, score_white
                )

                self.update_stats(agent_a_name, score_white, new_a)
                self.update_stats(agent_b_name, 1.0 - score_white, new_b)

                self.save_ratings()

                filename = (
                    f"match_{int(time.time())}_{agent_a_name}_vs_{agent_b_name}.json"
                )
                arena.save_transcript(filename)
                self.log_match(agent_a_name, agent_b_name, score_white, filename)

                print(f"Result: {result_str}")
                print(f"{agent_a_name}: {rating_a:.1f} -> {new_a:.1f}")
                print(f"{agent_b_name}: {rating_b:.1f} -> {new_b:.1f}")

                # Video Conversion
                if record_video:
                    video_path = self._queue_video_render(
                        transcript_file=filename, white=agent_a_name, black=agent_b_name
                    )
                    print(f"Queued replay video: {video_path}")

            except Exception as e:
                print(f"Match failed: {e}")
                # Don't abort the league, just log failure

        finally:
            # Explicit cleanup to free memory (crucial for local LLMs)
            if white and hasattr(white, "cleanup"):
                try:
                    white.cleanup()
                except:
                    pass
            if black and hasattr(black, "cleanup"):
                try:
                    black.cleanup()
                except:
                    pass

            del white
            del black
            import gc

            gc.collect()

    def print_leaderboard(self):
        print("\n=== LEADERBOARD ===")
        sorted_agents = sorted(
            self.ratings.items(), key=lambda x: x[1]["elo"], reverse=True
        )
        print(f"{'Name':<20} | {'ELO':<6} | {'Games':<5} | {'W/D/L':<10}")
        print("-" * 50)
        for name, stats in sorted_agents:
            wdl = f"{stats['wins']}/{stats['draws']}/{stats['losses']}"
            print(
                f"{name:<20} | {stats['elo']:.1f}   | {stats['games']:<5} | {wdl:<10}"
            )
        print("===================\n")
