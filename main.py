import os
import argparse
import chess
from bullet_chess_arena.arena import Arena
from bullet_chess_arena.agents.random_agent import RandomAgent
from bullet_chess_arena.agents.local_llm_agent import LocalLLMAgent
from bullet_chess_arena.agents.vlm_agent import VLMAgent
from bullet_chess_arena.agents.postech_api_agent import PostechAPIAgent
from bullet_chess_arena.agents.chessgpt_agent import ChessGPTAgent
from bullet_chess_arena.utils.config import (
    DEFAULT_WHITE_MODEL,
    DEFAULT_BLACK_MODEL,
    VLM_MODEL,
    MMPROJ_MODEL,
)


def main():
    parser = argparse.ArgumentParser(description="Bullet Chess Arena")

    # White Config
    parser.add_argument(
        "--white",
        type=str,
        default="llm",
        choices=["llm", "vlm", "random", "api", "api_timeaware", "chessgpt"],
        help="White agent type",
    )
    parser.add_argument(
        "--white-model", type=str, default=None, help="Model path for White (LLM/VLM)"
    )
    parser.add_argument(
        "--white-mmproj",
        type=str,
        default=MMPROJ_MODEL,
        help="Projector path for White (VLM only)",
    )

    # Black Config
    parser.add_argument(
        "--black",
        type=str,
        default="llm",
        choices=["llm", "vlm", "random", "api", "api_timeaware", "chessgpt"],
        help="Black agent type",
    )
    parser.add_argument(
        "--black-model", type=str, default=None, help="Model path for Black (LLM/VLM)"
    )
    parser.add_argument(
        "--black-mmproj",
        type=str,
        default=MMPROJ_MODEL,
        help="Projector path for Black (VLM only)",
    )

    # API Config
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API Key for Postech API Agent (overrides env var)",
    )

    parser.add_argument(
        "--postech-api-max-in-flight",
        type=int,
        default=None,
        help="Max concurrent Postech API requests per process (default: env or 2)",
    )
    parser.add_argument(
        "--white-api-mode",
        type=str,
        default="default",
        choices=["default", "fen", "ascii", "hybrid"],
        help="Prompt mode for White API agent",
    )
    parser.add_argument(
        "--white-api-style",
        type=str,
        default="react",
        choices=["react", "reflex"],
        help="Prompt style for White API agent",
    )
    parser.add_argument(
        "--black-api-mode",
        type=str,
        default="default",
        choices=["default", "fen", "ascii", "hybrid"],
        help="Prompt mode for Black API agent",
    )
    parser.add_argument(
        "--black-api-style",
        type=str,
        default="react",
        choices=["react", "reflex"],
        help="Prompt style for Black API agent",
    )

    parser.add_argument(
        "--white-api-model",
        type=str,
        default="gemini",
        choices=["gemini", "gpt", "claude"],
        help="API model type for White (gemini/gpt/claude)",
    )
    parser.add_argument(
        "--black-api-model",
        type=str,
        default="gemini",
        choices=["gemini", "gpt", "claude"],
        help="API model type for Black (gemini/gpt/claude)",
    )

    parser.add_argument(
        "--white-low-time-threshold-s",
        type=float,
        default=3.0,
        help="Low time threshold seconds for api_timeaware (white)",
    )
    parser.add_argument(
        "--black-low-time-threshold-s",
        type=float,
        default=3.0,
        help="Low time threshold seconds for api_timeaware (black)",
    )

    parser.add_argument(
        "--white-llm-style",
        type=str,
        default="react",
        choices=["react", "reflex"],
        help="Prompt style for White local LLM agent",
    )
    parser.add_argument(
        "--black-llm-style",
        type=str,
        default="react",
        choices=["react", "reflex"],
        help="Prompt style for Black local LLM agent",
    )

    parser.add_argument(
        "--white-vlm-style",
        type=str,
        default="react",
        choices=["react", "reflex"],
        help="Prompt style for White VLM agent",
    )
    parser.add_argument(
        "--black-vlm-style",
        type=str,
        default="react",
        choices=["react", "reflex"],
        help="Prompt style for Black VLM agent",
    )

    # Time Control
    parser.add_argument(
        "--time",
        type=float,
        default=1.0,
        help="Initial time in minutes (default 1.0 = 60s)",
    )
    parser.add_argument(
        "--increment", type=float, default=0.0, help="Increment in seconds per move"
    )

    args = parser.parse_args()

    if args.postech_api_max_in_flight is not None:
        os.environ["POSTECH_API_MAX_IN_FLIGHT"] = str(args.postech_api_max_in_flight)

    def resolve_model_path(agent_type, user_path, is_white):
        # If user specified a path, use it
        if user_path:
            return user_path

        # Otherwise, pick intelligent default
        if agent_type == "vlm":
            return VLM_MODEL
        elif agent_type == "llm":
            if is_white:
                return DEFAULT_WHITE_MODEL
            else:
                return DEFAULT_BLACK_MODEL
        return None

    def create_agent(agent_type, color, name, model_path, mmproj_path=None):
        if agent_type == "random":
            return RandomAgent(color, name)

        elif agent_type == "chessgpt":
            # Uses model path if provided, else default
            model_id = model_path or "Waterhorse/chessgpt-chat-v1"
            return ChessGPTAgent(color, name, model_id=model_id)

        elif agent_type == "api":
            # API Agent doesn't need model_path, but needs API key
            api_key = args.api_key or os.environ.get("POSTECH_API_KEY")
            if not api_key:
                print(
                    f"ERROR: API Key not found for {name}. Set --api-key or POSTECH_API_KEY env var."
                )
                return RandomAgent(color, f"{name}-Fallback")

            mode = args.white_api_mode if color == chess.WHITE else args.black_api_mode
            model_type = (
                args.white_api_model if color == chess.WHITE else args.black_api_model
            )
            style = (
                args.white_api_style if color == chess.WHITE else args.black_api_style
            )
            return PostechAPIAgent(
                color,
                name,
                api_key=api_key,
                prompt_mode=mode,
                prompt_style=style,
                model_type=model_type,
            )

        elif agent_type == "api_timeaware":
            from bullet_chess_arena.agents.time_aware_api_agent import (
                TimeAwarePostechAPIAgent,
            )

            api_key = args.api_key or os.environ.get("POSTECH_API_KEY")
            if not api_key:
                print(
                    f"ERROR: API Key not found for {name}. Set --api-key or POSTECH_API_KEY env var."
                )
                return RandomAgent(color, f"{name}-Fallback")

            mode = args.white_api_mode if color == chess.WHITE else args.black_api_mode
            model_type = (
                args.white_api_model if color == chess.WHITE else args.black_api_model
            )
            thresh = (
                args.white_low_time_threshold_s
                if color == chess.WHITE
                else args.black_low_time_threshold_s
            )
            return TimeAwarePostechAPIAgent(
                color,
                name,
                api_key=api_key,
                prompt_mode=mode,
                model_type=model_type,
                low_time_threshold_s=thresh,
                normal_style="react",
                low_time_style="reflex",
            )

        elif agent_type == "llm":
            if not os.path.exists(model_path):
                print(f"WARNING: Model {model_path} not found. Using Random.")
                return RandomAgent(color, f"{name}-Fallback")
            style = (
                args.white_llm_style if color == chess.WHITE else args.black_llm_style
            )
            return LocalLLMAgent(color, name, model_path, prompt_style=style)

        elif agent_type == "vlm":
            if not os.path.exists(model_path) or (
                mmproj_path and not os.path.exists(mmproj_path)
            ):
                print(f"WARNING: VLM Model/Projector not found. Using Random.")
                return RandomAgent(color, f"{name}-Fallback")
            style = (
                args.white_vlm_style if color == chess.WHITE else args.black_vlm_style
            )
            return VLMAgent(color, name, model_path, mmproj_path, prompt_style=style)

        raise ValueError(f"Unknown agent type: {agent_type}")

    # Resolve paths
    white_path = resolve_model_path(args.white, args.white_model, is_white=True)
    black_path = resolve_model_path(args.black, args.black_model, is_white=False)

    white_agent = create_agent(
        args.white, chess.WHITE, "White", white_path, args.white_mmproj
    )
    black_agent = create_agent(
        args.black, chess.BLACK, "Black", black_path, args.black_mmproj
    )

    # Enable visual capture if any agent is VLM
    capture_visual = args.white == "vlm" or args.black == "vlm"

    # Convert minutes to seconds
    time_limit_sec = args.time * 60.0

    arena = Arena(
        white_agent,
        black_agent,
        capture_visual=capture_visual,
        time_limit=time_limit_sec,
        increment=args.increment,
    )
    arena.run_match()
    arena.save_transcript()


if __name__ == "__main__":
    main()
