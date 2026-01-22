import argparse
import time
import random
from bullet_chess_arena.tournament import TournamentManager


def main():
    parser = argparse.ArgumentParser(description="Bullet Chess Arena League")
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

    args = parser.parse_args()

    # Default is reset=True unless --keep-ratings is passed
    tm = TournamentManager(reset_ratings=not args.keep_ratings)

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
    tm.run_league(time_limit=args.time * 60.0, rounds=args.rounds, video=args.video)

    # Final leaderboard
    tm.print_leaderboard()


if __name__ == "__main__":
    main()
