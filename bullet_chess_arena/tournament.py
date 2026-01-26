import json
import os
import random
import time
import chess
import subprocess
import concurrent.futures
import sys
import threading
import os
import contextlib
import io
from .elo import EloSystem
from .arena import Arena
from .agents.random_agent import RandomAgent
from .agents.local_llm_agent import LocalLLMAgent
from .agents.vlm_agent import VLMAgent
from .agents.postech_api_agent import PostechAPIAgent
from .agents.time_aware_api_agent import TimeAwarePostechAPIAgent
from .agents.chessgpt_agent import ChessGPTAgent
from .agents.llm_rpc_agent import LlamaRPCChessAgent
from .agents.chessgpt_rpc_agent import ChessGPTRPCChessAgent
from .agents.vlm_rpc_agent import VLMRPCChessAgent
from bullet_chess_arena.inference.llama_pool import (
    LlamaModelKey,
    LlamaServerHandle,
    LlamaServerPool,
)
from .utils.config import MODELS_DIR, MMPROJ_MODEL


class TournamentManager:
    def __init__(
        self, data_dir="data", reset_ratings=False, registry_file="agents.json"
    ):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self.ratings_file = os.path.join(data_dir, "ratings.json")
        self.history_file = os.path.join(data_dir, "history.jsonl")
        self.registry_file = registry_file

        self.matches_dir = os.path.join(self.data_dir, "matches")
        os.makedirs(self.matches_dir, exist_ok=True)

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

        self._progress_total: int = 0
        self._progress_done: int = 0
        self._progress_start: float = 0.0

        self._live_enabled: bool = False

        # Prevent multiple concurrent heavy local model loads (desktop/limited RAM).
        self._heavy_local_sema = threading.Semaphore(1)

        self._llama_pool: LlamaServerPool | None = None

    def configure_llama_pool(
        self,
        *,
        capacity: int,
        base_port: int = 5555,
        authkey: str = "bullet-chess-arena",
        host: str = "127.0.0.1",
        gpu_devices: list[str] | None = None,
    ) -> None:
        if capacity <= 0:
            self._llama_pool = None
            return

        # Hard cap: at most 2 local models loaded concurrently.
        capacity = min(int(capacity), 2)

        self._llama_pool = LlamaServerPool(
            capacity=capacity,
            host=host,
            base_port=base_port,
            authkey=authkey,
            gpu_devices=gpu_devices,
            log_dir=os.path.join(self.data_dir, "servers"),
        )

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
                data = json.load(f)
                if isinstance(data, dict):
                    return {k: v for k, v in data.items() if not v.get("disabled")}
                return data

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
            "transcript": (
                os.path.relpath(transcript_file, self.data_dir)
                if os.path.isabs(transcript_file)
                else transcript_file
            ),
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
            prompt_mode = config.get("prompt_mode", "default")
            prompt_style = config.get("prompt_style", "react")
            return PostechAPIAgent(
                color,
                name,
                api_key=api_key,
                model_type=model_type,
                prompt_mode=prompt_mode,
                prompt_style=prompt_style,
            )

        elif atype == "api_timeaware":
            api_key = os.environ.get(config.get("api_key_env", "POSTECH_API_KEY")) or ""
            model_type = config.get("model_type", "gemini")
            prompt_mode = config.get("prompt_mode", "default")
            low_time_threshold_s = float(config.get("low_time_threshold_s", 3.0))
            normal_style = config.get("normal_style", "react")
            low_time_style = config.get("low_time_style", "reflex")
            return TimeAwarePostechAPIAgent(
                color,
                name,
                api_key=api_key,
                model_type=model_type,
                prompt_mode=prompt_mode,
                low_time_threshold_s=low_time_threshold_s,
                normal_style=normal_style,
                low_time_style=low_time_style,
            )

        elif atype == "llm":
            path = config.get("path") or os.path.join(
                MODELS_DIR, config.get("model", "")
            )
            ctx = int(config.get("context_window", 2048))
            # Read prompt_mode from config, default to "hybrid"
            mode = config.get("prompt_mode", "hybrid")
            style = config.get("prompt_style", "react")
            return LocalLLMAgent(
                color,
                name,
                model_path=path,
                context_window=ctx,
                prompt_mode=mode,
                prompt_style=style,
            )

        elif atype == "llm_rpc":
            host = config.get("host", "127.0.0.1")
            port = int(config.get("port", 5555))
            authkey = config.get("authkey", "bullet-chess-arena")
            ctx = int(config.get("context_window", 4096))
            mode = config.get("prompt_mode", "hybrid")
            style = config.get("prompt_style", "react")
            return LlamaRPCChessAgent(
                color,
                name,
                host=host,
                port=port,
                authkey=authkey,
                context_window=ctx,
                prompt_mode=mode,
                prompt_style=style,
            )

        elif atype == "vlm":
            path = config.get("path") or os.path.join(
                MODELS_DIR, config.get("model", "")
            )
            proj = config.get("mmproj") or os.path.join(
                MODELS_DIR, config.get("mmproj_model", "mmproj-model-f16.gguf")
            )
            ctx = int(config.get("context_window", 2048))
            style = config.get("prompt_style", "react")
            return VLMAgent(
                color,
                name,
                model_path=path,
                mmproj_path=proj,
                context_window=ctx,
                prompt_style=style,
            )

        elif atype == "chessgpt":
            model_id = config.get("model_id", "Waterhorse/chessgpt-chat-v1")
            device = config.get("device", "cuda")
            style = config.get("prompt_style", "react")
            return ChessGPTAgent(
                color, name, model_id=model_id, device=device, prompt_style=style
            )

        raise ValueError(f"Unknown agent type: {atype}")

    def _llm_key_for_agent(self, name: str) -> tuple[LlamaModelKey, dict]:
        cfg = self.registry.get(name) or {}
        path = cfg.get("path") or os.path.join(MODELS_DIR, cfg.get("model", ""))
        ctx = int(cfg.get("context_window", 2048))
        n_gpu_layers = int(cfg.get("n_gpu_layers", -1))

        key = LlamaModelKey(
            model_path=path,
            mmproj_path=None,
            chat_handler=None,
            n_ctx=ctx,
            n_gpu_layers=n_gpu_layers,
        )
        return key, cfg

    def _chessgpt_key_for_agent(self, name: str) -> tuple[LlamaModelKey, dict]:
        cfg = self.registry.get(name) or {}
        model_id = cfg.get("model_id", "models/chessgpt-chat-v1.Q4_K.gguf")
        if not os.path.exists(model_id):
            default_path = os.path.join("models", "chessgpt-chat-v1.Q4_K.gguf")
            if os.path.exists(default_path):
                model_id = default_path

        ctx = int(cfg.get("context_window", 2048))
        n_gpu_layers = int(cfg.get("n_gpu_layers", -1))

        key = LlamaModelKey(
            model_path=model_id,
            mmproj_path=None,
            chat_handler=None,
            n_ctx=ctx,
            n_gpu_layers=n_gpu_layers,
        )
        return key, cfg

    def _vlm_key_for_agent(self, name: str) -> tuple[LlamaModelKey, dict]:
        cfg = self.registry.get(name) or {}
        path = cfg.get("path") or os.path.join(MODELS_DIR, cfg.get("model", ""))
        mmproj = cfg.get("mmproj") or os.path.join(
            MODELS_DIR, cfg.get("mmproj_model", "mmproj-model-f16.gguf")
        )
        ctx = int(cfg.get("context_window", 4096))
        n_gpu_layers = int(cfg.get("n_gpu_layers", -1))

        # Auto-select chat handler based on model name.
        chat_handler = "qwen25vl" if "qwen" in str(path).lower() else "llava15"

        key = LlamaModelKey(
            model_path=path,
            mmproj_path=mmproj,
            chat_handler=chat_handler,
            n_ctx=ctx,
            n_gpu_layers=n_gpu_layers,
        )
        return key, cfg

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

    def run_league(
        self,
        time_limit=60.0,
        rounds=1,
        video=False,
        parallel=1,
        leaderboard_every: int = 25,
        live: bool = False,
        live_refresh_s: float = 0.5,
        match_verbose: bool = False,
    ):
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

        if parallel < 1:
            parallel = 1

        scheduled: list[tuple[int, str, str]] = []
        idx = 0
        for r in range(rounds):
            print(f"\n=== League Round {r+1}/{rounds} ===")

            # Shuffle pairs for variety
            random.shuffle(pairs)

            for agent_a, agent_b in pairs:
                scheduled.append((idx, agent_a, agent_b))
                idx += 1
                scheduled.append((idx, agent_b, agent_a))
                idx += 1

        self._progress_total = len(scheduled)
        self._progress_done = 0
        self._progress_start = time.time()
        self._live_enabled = bool(live)

        def maybe_print_leaderboard():
            if leaderboard_every <= 0:
                return
            if self._progress_done % leaderboard_every == 0:
                self.print_leaderboard()

        self._print_progress(force=True)

        live_display: _LiveLeagueDisplay | None = None
        if live:
            live_display = _LiveLeagueDisplay(
                refresh_s=live_refresh_s, max_games=parallel
            )
            live_display.start()

        try:
            if parallel == 1:
                for i, w, b in scheduled:
                    res = self.play_match(
                        w,
                        b,
                        time_limit=time_limit,
                        record_video=video,
                        idx=i,
                        on_update=live_display.on_update if live_display else None,
                        match_verbose=match_verbose,
                    )
                    self.apply_match_result(res)
                    maybe_print_leaderboard()
            else:
                print(f"\nRunning matches in parallel: {parallel}")

                results: dict[int, dict] = {}
                next_to_apply = 0

                with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as ex:
                    it = iter(scheduled)
                    in_flight: set[concurrent.futures.Future] = set()

                    def submit_next() -> None:
                        nonlocal in_flight
                        try:
                            i, w, b = next(it)
                        except StopIteration:
                            return

                        fut = ex.submit(
                            self.play_match,
                            w,
                            b,
                            time_limit,
                            video,
                            i,
                            live_display.on_update if live_display else None,
                            match_verbose,
                        )
                        in_flight.add(fut)

                    # Prime the pump
                    for _ in range(parallel):
                        submit_next()

                    while in_flight:
                        done, in_flight = concurrent.futures.wait(
                            in_flight,
                            timeout=0.5,
                            return_when=concurrent.futures.FIRST_COMPLETED,
                        )

                        for fut in done:
                            r = fut.result()
                            results[r["idx"]] = r
                            submit_next()

                        # Apply in-order results as soon as available.
                        while next_to_apply in results:
                            self.apply_match_result(results.pop(next_to_apply))
                            next_to_apply += 1
                            maybe_print_leaderboard()

                # Safety: apply anything left (should be none).
                while next_to_apply in results:
                    self.apply_match_result(results.pop(next_to_apply))
                    next_to_apply += 1
                    maybe_print_leaderboard()

        finally:
            self._print_progress(force=True)

            if live_display is not None:
                live_display.stop()
                self._print_progress(force=True)

            if video:
                self.render_pending_videos()

            if self._llama_pool is not None:
                self._llama_pool.shutdown()

    def _print_progress(self, force: bool = False):
        if self._progress_total <= 0:
            return

        if self._live_enabled:
            return

        done = self._progress_done
        total = self._progress_total

        elapsed = max(0.001, time.time() - self._progress_start)
        rate = done / elapsed
        remaining = total - done
        eta_s = remaining / rate if rate > 0 else float("inf")

        pct = (done / total) * 100.0
        eta_txt = (
            "?"
            if eta_s == float("inf")
            else f"{int(eta_s // 60)}m{int(eta_s % 60):02d}s"
        )

        msg = f"Progress: {done}/{total} ({pct:.1f}%) | ETA {eta_txt}"
        if force:
            print(msg)
        else:
            sys.stdout.write("\r" + msg + " " * 10)
            sys.stdout.flush()

    def play_match(
        self,
        agent_a_name,
        agent_b_name,
        time_limit=60.0,
        record_video=False,
        idx: int | None = None,
        on_update=None,
        match_verbose: bool = False,
    ):
        """Play a single match and return data needed for Elo/logging.

        This function is safe to run in parallel threads. It does not mutate ratings/history.
        """
        if on_update is None:
            print(f"--- Match: {agent_a_name} (White) vs {agent_b_name} (Black) ---")

        white = None
        black = None
        result = {
            "idx": -1 if idx is None else idx,
            "white": agent_a_name,
            "black": agent_b_name,
            "result_str": "*",
            "score_white": 0.5,
            "transcript": None,
            "record_video": record_video,
        }

        quiet_out = contextlib.nullcontext()
        quiet_err = contextlib.nullcontext()
        if on_update is not None:
            quiet_out = contextlib.redirect_stdout(io.StringIO())
            quiet_err = contextlib.redirect_stderr(io.StringIO())

        pooled_handles: list[LlamaServerHandle] = []

        try:
            with quiet_out, quiet_err:
                a_type = self.registry.get(agent_a_name, {}).get("type")
                b_type = self.registry.get(agent_b_name, {}).get("type")

                # If pool is enabled, route local agents through pooled RPC servers.
                if self._llama_pool is not None and a_type == "llm":
                    key, cfg = self._llm_key_for_agent(agent_a_name)
                    h = self._llama_pool.acquire(key)
                    pooled_handles.append(h)
                    white = LlamaRPCChessAgent(
                        chess.WHITE,
                        agent_a_name,
                        host=h.host,
                        port=h.port,
                        authkey=h.authkey,
                        context_window=int(cfg.get("context_window", 4096)),
                        prompt_mode=cfg.get("prompt_mode", "hybrid"),
                        prompt_style=cfg.get("prompt_style", "react"),
                    )
                elif self._llama_pool is not None and a_type == "chessgpt":
                    key, cfg = self._chessgpt_key_for_agent(agent_a_name)
                    h = self._llama_pool.acquire(key)
                    pooled_handles.append(h)
                    white = ChessGPTRPCChessAgent(
                        chess.WHITE,
                        agent_a_name,
                        host=h.host,
                        port=h.port,
                        authkey=h.authkey,
                        prompt_style=cfg.get("prompt_style", "react"),
                    )
                elif self._llama_pool is not None and a_type == "vlm":
                    key, cfg = self._vlm_key_for_agent(agent_a_name)
                    h = self._llama_pool.acquire(key)
                    pooled_handles.append(h)
                    white = VLMRPCChessAgent(
                        chess.WHITE,
                        agent_a_name,
                        host=h.host,
                        port=h.port,
                        authkey=h.authkey,
                        prompt_style=cfg.get("prompt_style", "react"),
                    )
                else:
                    white = self.create_agent(agent_a_name, chess.WHITE)

                if self._llama_pool is not None and b_type == "llm":
                    key, cfg = self._llm_key_for_agent(agent_b_name)
                    h = self._llama_pool.acquire(key)
                    pooled_handles.append(h)
                    black = LlamaRPCChessAgent(
                        chess.BLACK,
                        agent_b_name,
                        host=h.host,
                        port=h.port,
                        authkey=h.authkey,
                        context_window=int(cfg.get("context_window", 4096)),
                        prompt_mode=cfg.get("prompt_mode", "hybrid"),
                        prompt_style=cfg.get("prompt_style", "react"),
                    )
                elif self._llama_pool is not None and b_type == "chessgpt":
                    key, cfg = self._chessgpt_key_for_agent(agent_b_name)
                    h = self._llama_pool.acquire(key)
                    pooled_handles.append(h)
                    black = ChessGPTRPCChessAgent(
                        chess.BLACK,
                        agent_b_name,
                        host=h.host,
                        port=h.port,
                        authkey=h.authkey,
                        prompt_style=cfg.get("prompt_style", "react"),
                    )
                elif self._llama_pool is not None and b_type == "vlm":
                    key, cfg = self._vlm_key_for_agent(agent_b_name)
                    h = self._llama_pool.acquire(key)
                    pooled_handles.append(h)
                    black = VLMRPCChessAgent(
                        chess.BLACK,
                        agent_b_name,
                        host=h.host,
                        port=h.port,
                        authkey=h.authkey,
                        prompt_style=cfg.get("prompt_style", "react"),
                    )
                else:
                    black = self.create_agent(agent_b_name, chess.BLACK)

                is_vlm = "vlm" in [
                    self.registry[agent_a_name]["type"],
                    self.registry[agent_b_name]["type"],
                ]

                arena = Arena(
                    white_agent=white,
                    black_agent=black,
                    time_limit=time_limit,
                    increment=0.0,
                    capture_visual=is_vlm,
                    verbose=bool(match_verbose) and on_update is None,
                    on_update=_wrap_match_update(
                        on_update,
                        idx=-1 if idx is None else idx,
                        white=agent_a_name,
                        black=agent_b_name,
                    ),
                )

                if on_update is not None:
                    on_update(
                        {
                            "type": "start",
                            "idx": -1 if idx is None else idx,
                            "white": agent_a_name,
                            "black": agent_b_name,
                        }
                    )

                arena.run_match()
                result_str = arena.match_result.get("result", "*")
                result["result_str"] = result_str

                score_white = 0.5
                if result_str == "1-0":
                    score_white = 1.0
                elif result_str == "0-1":
                    score_white = 0.0
                result["score_white"] = score_white

                stamp = int(time.time())
                prefix = (
                    f"match_{stamp}_" if idx is None else f"match_{stamp}_{idx:06d}_"
                )
                filename = f"{prefix}{agent_a_name}_vs_{agent_b_name}.json"
                transcript_path = os.path.join(self.matches_dir, filename)
                arena.save_transcript(transcript_path, verbose=on_update is None)
                result["transcript"] = transcript_path

                if record_video:
                    video_path = self._queue_video_render(
                        transcript_file=filename,
                        white=agent_a_name,
                        black=agent_b_name,
                    )
                    if on_update is None:
                        print(f"Queued replay video: {video_path}")

                return result

        except Exception as e:
            if on_update is None:
                print(f"Match failed: {e}")
            return result

        finally:
            if self._llama_pool is not None:
                for h in pooled_handles:
                    self._llama_pool.release(h)

            if white and hasattr(white, "cleanup"):
                try:
                    white.cleanup()
                except Exception:
                    pass
            if black and hasattr(black, "cleanup"):
                try:
                    black.cleanup()
                except Exception:
                    pass

            del white
            del black
            import gc

            gc.collect()

    def apply_match_result(self, match_result: dict):
        """Apply Elo + persistent logs from a play_match() result."""
        white = match_result["white"]
        black = match_result["black"]
        score_white = match_result["score_white"]

        rating_a = self.get_agent_rating(white)
        rating_b = self.get_agent_rating(black)

        new_a, new_b = self.elo.calculate_new_ratings(rating_a, rating_b, score_white)
        self.update_stats(white, score_white, new_a)
        self.update_stats(black, 1.0 - score_white, new_b)
        self.save_ratings()

        transcript = match_result.get("transcript")
        if transcript:
            self.log_match(white, black, score_white, transcript)

        if not self._live_enabled:
            print(f"Result: {match_result.get('result_str', '*')}")
            print(f"{white}: {rating_a:.1f} -> {new_a:.1f}")
            print(f"{black}: {rating_b:.1f} -> {new_b:.1f}")

        self._progress_done += 1
        self._print_progress()

    def run_match(
        self, agent_a_name, agent_b_name, time_limit=60.0, record_video=False
    ):
        res = self.play_match(
            agent_a_name, agent_b_name, time_limit=time_limit, record_video=record_video
        )
        self.apply_match_result(res)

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


def _wrap_match_update(cb, *, idx: int, white: str, black: str):
    if cb is None:
        return None

    def _inner(event: dict):
        event = dict(event)
        event["idx"] = idx
        event["white"] = white
        event["black"] = black
        cb(event)

    return _inner


class _LiveLeagueDisplay:
    def __init__(self, refresh_s: float = 0.5, max_games: int = 2):
        self.refresh_s = max(0.1, float(refresh_s))
        self.max_games = max(1, int(max_games))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self._games: dict[int, dict] = {}

    def start(self):
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def on_update(self, event: dict):
        idx = event.get("idx")
        if not isinstance(idx, int):
            return

        with self._lock:
            g = self._games.get(idx)
            if g is None:
                g = {
                    "idx": idx,
                    "white": event.get("white"),
                    "black": event.get("black"),
                    "expected_moves": 100,
                    "move_number": 0,
                    "last_action": "",
                    "turn": "?",
                    "time_remaining": 0.0,
                    "think_duration": 0.0,
                    "fen_after": chess.STARTING_FEN,
                    "status": "running",
                    "result": None,
                    "last_update": time.time(),
                }
                self._games[idx] = g

            if event.get("type") == "move":
                g["move_number"] = int(event.get("move_number", g["move_number"]))
                g["last_action"] = str(event.get("action", g["last_action"]))
                g["turn"] = "W" if bool(event.get("is_white")) else "B"
                g["time_remaining"] = float(
                    event.get("time_remaining", g["time_remaining"])
                )
                g["think_duration"] = float(
                    event.get("think_duration", g["think_duration"])
                )
                g["fen_after"] = str(event.get("fen_after", g["fen_after"]))

                expected = int(g.get("expected_moves", 100))
                if expected < 1:
                    expected = 100
                if g["move_number"] >= int(expected * 0.95):
                    g["expected_moves"] = expected * 2

            if event.get("type") == "start":
                g["status"] = "running"

            if event.get("type") == "end":
                g["status"] = "done"
                g["result"] = str(event.get("result", "Unknown"))

            g["last_update"] = time.time()

    def _render(self) -> str:
        with self._lock:
            games = sorted(self._games.values(), key=lambda x: x["idx"])

        # Show the most recently updated running games (cap to max_games).
        running = [g for g in games if g.get("status") == "running"]
        running.sort(key=lambda g: float(g.get("last_update", 0.0)), reverse=True)
        show = running[: self.max_games]
        if not show:
            done = [g for g in games if g.get("status") == "done"]
            done.sort(key=lambda g: float(g.get("last_update", 0.0)), reverse=True)
            show = done[:1]

        lines: list[str] = []
        lines.append("Live games (estimated progress by move count)")
        lines.append("")

        for g in show:
            idx = int(g["idx"])
            expected = int(g.get("expected_moves", 100))
            move_no = int(g.get("move_number", 0))
            pct = 0.0 if expected <= 0 else min(1.0, move_no / expected)
            bar_w = 24
            filled = int(bar_w * pct)
            bar = "[" + ("#" * filled) + ("." * (bar_w - filled)) + "]"

            title = f"Game {idx} | {g.get('white')} vs {g.get('black')}"
            if g.get("status") == "done":
                title += f" | {g.get('result')}"

            lines.append(title)
            lines.append(
                f"{bar} {pct*100:5.1f}%  move {move_no}/{expected}  turn {g.get('turn')}  last {g.get('last_action')}"
            )
            lines.append(
                f"t_rem {float(g.get('time_remaining', 0.0)):.2f}s  think {float(g.get('think_duration', 0.0)):.3f}s"
            )
            try:
                b = chess.Board(str(g.get("fen_after", chess.STARTING_FEN)))
                lines.append(str(b))
            except Exception:
                lines.append("(board render failed)")
            lines.append("")

        return "\n".join(lines).rstrip() + "\n"

    def _run(self):
        is_tty = hasattr(sys.stdout, "isatty") and sys.stdout.isatty()
        term = os.environ.get("TERM", "")
        if not is_tty or term in {"", "dumb"}:
            # Don't spam non-interactive logs (e.g. sbatch output).
            return

        # Hide cursor
        sys.stdout.write("\x1b[?25l")
        sys.stdout.flush()
        while not self._stop.is_set():
            text = self._render()
            # Clear screen + scrollback, then move cursor home.
            sys.stdout.write("\x1b[H\x1b[2J\x1b[3J")
            sys.stdout.write(text)
            sys.stdout.flush()
            time.sleep(self.refresh_s)

        # Show cursor
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()
