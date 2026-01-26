# Bullet Chess Arena

A robust benchmarking platform for LLM-based chess agents under real-time constraints. This project allows you to pit various Large Language Models (LLMs) against each other in **Bullet Chess** (e.g., 1+0, 10+0) to evaluate not just their move quality, but their ability to manage time and reason efficiently.

This repository uses the [gym-bullet-chess](https://github.com/ChoiCube84/gym-bullet-chess) environment.

## Features

*   **Round-Robin League**: Automated tournament system where every agent plays every other agent.
*   **Diverse Agent Support**:
    *   **Local LLMs**: Llama-3, Qwen-2.5, etc. (via `llama-cpp-python`).
    *   **Specialized Models**: ChessGPT-3B (GGUF).
    *   **APIs**: OpenAI (GPT-4/5), Anthropic (Claude-3), Google (Gemini-Pro) via Postech API.
    *   **Vision Models (VLM)**: LLaVA (sees the board image).
*   **Time Management**: Agents must track their own clock. If they think too long, they lose on time.
*   **Video Replays**: Automatically generates MP4 videos of every match, visualizing the board, clock, and the agent's internal "thought" process.
*   **ELO Rating**: Tracks and updates ELO ratings across tournament rounds.

## Installation

1.  **Clone and Setup Environment**:
    ```bash
    git clone https://github.com/ChoiCube84/bullet-chess-arena.git
    cd bullet-chess-arena
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```

2.  **Download Models & Assets**:
    Use the utility script to download necessary GGUF models and board assets.
    ```bash
    # Download everything (Assets + ChessGPT + Local LLMs + VLMs)
    python download_all.py --all

    # Or download specific components
    python download_all.py --assets      # Board images (Required for video/VLM)
    python download_all.py --chessgpt    # ChessGPT-3B
    ```

### Cluster: Download Only What agents.json References

If you're running on a cluster and want to prefetch just the GGUF/mmproj files referenced by `agents.json`:

```bash
# Show what would be downloaded
python cluster_download_models.py --dry-run

# Download into a shared models directory
python cluster_download_models.py --models-dir models

# Include VLM assets (only if your agents.json references them)
python cluster_download_models.py --include-vlm --models-dir models
```

## Configuration

Define your agents in `agents.json`. The system auto-generates a default one if missing.

**Example `agents.json`**:
```json
{
  "RandomBot": {
    "type": "random"
  },
  "ChessGPT-3B": {
    "type": "chessgpt",
    "model_id": "models/chessgpt-chat-v1.Q4_K.gguf",
    "device": "cpu"
  },
  "Llama-3.2-Hybrid": {
    "type": "llm",
    "model": "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    "prompt_mode": "hybrid", 
    "context_window": 4096
  },
  "Gemini-Pro-3": {
    "type": "api",
    "api_key_env": "POSTECH_API_KEY",
    "model_type": "gemini"
  }
}
```

**Prompt Modes** (for Local/API LLMs):
*   `"default"`: Standard ReAct prompt ("Reason first...").
*   `"fen"`: Only provides the FEN string.
*   `"ascii"`: Provides an ASCII representation of the board.
*   `"hybrid"`: Provides both FEN and ASCII board.

## Usage

### Run a Tournament (League)

Run a round-robin league where every defined agent plays every other agent.

```bash
# Run 10 rounds (each pair plays 20 games), 10-minute time control, with video recording
export POSTECH_API_KEY="your_key_here"  # If using API agents
python run_tournament.py --rounds 10 --time 10.0 --video
```

**Arguments**:
*   `--rounds N`: Number of full league cycles.
*   `--time N`: Time control in minutes (default: 1.0).
*   `--video`: Enable MP4 video generation for all matches.
*   `--keep-ratings`: Don't reset ELO ratings (continue from previous run).
*   `--leaderboard`: Show current standings and exit.

### Run a Single Match (CLI)

For quick testing or specific matchups without the tournament overhead.

```bash
# ChessGPT (White) vs Random (Black)
python main.py --white chessgpt --black random --time 1.0

# API Agent vs Local LLM
python main.py --white api --white-api-model gpt --black llm --black-model "Llama-3.2-..."
```

## Output

*   **`data/history.jsonl`**: Log of all match results.
*   **`data/ratings.json`**: Current ELO ratings and stats.
*   **`data/videos/`**: MP4 replays of matches.
*   **`match_*.json`**: Detailed transcripts of the most recent matches (saved in root or data dir).

## License

GNU General Public License v3.0 (GPL-3.0). See `LICENSE` file.

This project relies on `python-chess` and `gym-bullet-chess`, which are GPL-licensed.
