import argparse
import time
import random
import os
import argparse
from bullet_chess_arena.tournament import TournamentManager


def main():
    parser = argparse.ArgumentParser(description="Bullet Chess Arena League")

    parser.add_argument(
        "--data-dir",
        type=str,
        default="data",
        help="Output directory for ratings/history/matches/videos (cluster-safe)",
    )
    parser.add_argument(
        "--registry-file",
        type=str,
        default="agents.json",
        help="Path to agent registry JSON",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        help="Number of full league rounds (pairs play twice per round)",
    )
    parser.add_argument(
        "--leaderboard", action="store_true", help="Show leaderboard and exit"
    )
    parser.add_argument("--time", type=float, default=1.0, help="Time limit in minutes")
    parser.add_argument(
        "--keep-ratings",
        action="store_true",
        help="Don't reset ratings (resume tournament)",
    )

    parser.add_argument(
        "--video", action="store_true", help="Record MP4 video for every match"
    )

    parser.add_argument(
        "--parallel",
        type=int,
        default=1,
        help="Number of matches to run concurrently (default 1)",
    )

    parser.add_argument(
        "--leaderboard-every",
        type=int,
        default=25,
        help="Print leaderboard every N matches (0 to disable; default 25)",
    )

    parser.add_argument(
        "--live",
        action="store_true",
        help="Show live per-game boards/progress (TTY only; not recommended for sbatch logs)",
    )

    parser.add_argument(
        "--live-refresh-s",
        type=float,
        default=0.5,
        help="Refresh interval for --live (seconds)",
    )

    parser.add_argument(
        "--match-verbose",
        action="store_true",
        help="Print per-move details for each match (very spammy)",
    )

    parser.add_argument(
        "--postech-api-max-in-flight",
        type=int,
        default=None,
        help="Max concurrent Postech API requests per process (default: env or 2)",
    )

    parser.add_argument(
        "--llama-pool-size",
        type=int,
        default=0,
        help="(Deprecated) Use --local-model-pool-size. Max concurrently loaded local models via RPC pool (default 0 = disabled)",
    )
    parser.add_argument(
        "--llama-pool-base-port",
        type=int,
        default=5555,
        help="(Deprecated) Use --local-model-pool-base-port",
    )
    parser.add_argument(
        "--llama-pool-authkey",
        type=str,
        default="bullet-chess-arena",
        help="(Deprecated) Use --local-model-pool-authkey",
    )

    parser.add_argument(
        "--local-model-pool-size",
        type=int,
        default=None,
        help="Max concurrently loaded local models (llm/chessgpt/vlm) via RPC pool (hard cap 2). 0 disables.",
    )
    parser.add_argument(
        "--local-model-pool-base-port",
        type=int,
        default=None,
        help="Base port for local model RPC pool servers",
    )
    parser.add_argument(
        "--local-model-pool-authkey",
        type=str,
        default=None,
        help="Auth key for local model RPC pool servers",
    )

    parser.add_argument(
        "--local-model-pool-gpus",
        type=str,
        default=None,
        help="Comma-separated GPU ids for pool slots (e.g. '0,1'); if unset, inherit CUDA_VISIBLE_DEVICES",
    )

    parser.add_argument(
        "--agents",
        type=str,
        default=None,
        help="Comma-separated list of agent names to include (default: all)",
    )

    args = parser.parse_args()

    if args.postech_api_max_in_flight is not None:
        os.environ["POSTECH_API_MAX_IN_FLIGHT"] = str(args.postech_api_max_in_flight)

    # Default is reset=True unless --keep-ratings is passed
    tm = TournamentManager(
        data_dir=args.data_dir,
        reset_ratings=not args.keep_ratings,
        registry_file=args.registry_file,
    )

    pool_size = args.local_model_pool_size
    if pool_size is None:
        pool_size = args.llama_pool_size
    pool_base_port = args.local_model_pool_base_port
    if pool_base_port is None:
        pool_base_port = args.llama_pool_base_port
    pool_authkey = args.local_model_pool_authkey
    if pool_authkey is None:
        pool_authkey = args.llama_pool_authkey

    pool_gpus = args.local_model_pool_gpus
    gpu_devices = None
    if pool_gpus:
        gpu_devices = [s.strip() for s in pool_gpus.split(",") if s.strip()]

    if pool_size and pool_size > 0:
        tm.configure_llama_pool(
            capacity=int(pool_size),
            base_port=int(pool_base_port),
            authkey=str(pool_authkey),
            gpu_devices=gpu_devices,
        )

    # If live UI is enabled, default to no periodic leaderboard spam unless user
    # explicitly set a different value.
    if args.live and args.leaderboard_every == 25:
        args.leaderboard_every = 0

    if args.agents:
        names = [s.strip() for s in args.agents.split(",") if s.strip()]
        tm.registry = {k: v for (k, v) in tm.registry.items() if k in set(names)}

    if args.leaderboard:
        tm.print_leaderboard()
        return

    print(f"Starting League for {args.rounds} rounds...")
    print(f"Time Control: {args.time}m")
    tm.print_leaderboard()

    agents = list(tm.registry.keys())
    if len(agents) < 2:
        print("Not enough agents in registry to run a league.")
        print("Please edit 'agents.json' to add more agents.")
        return

    # Run the round-robin league
    tm.run_league(
        time_limit=args.time * 60.0,
        rounds=args.rounds,
        video=args.video,
        parallel=args.parallel,
        leaderboard_every=args.leaderboard_every,
        live=args.live,
        live_refresh_s=args.live_refresh_s,
        match_verbose=args.match_verbose,
    )

    # Final leaderboard
    tm.print_leaderboard()


if __name__ == "__main__":
    main()
