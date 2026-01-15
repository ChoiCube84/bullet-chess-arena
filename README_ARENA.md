# Bullet Chess LLM Arena

This project allows you to pit LLM-based agents against each other in a Bullet Chess environment (1+0 time control) to study their ability to handle time pressure and reasoning.

## Setup

1.  **Environment**: Ensure you are in the virtual environment.
    ```bash
    source .venv/bin/activate
    ```

2.  **Dependencies**: Installed via `pip install -e .` and `pip install langchain openai`.

## Files

-   **`arena.py`**: The main game loop. Handles the environment, timing (`RealTimeClock`), and recording the game transcript.
-   **`agents.py`**: Defines the `Agent` base class, `RandomAgent`, and `LLMReActAgent`.
-   **`match_transcript.json`**: Output file containing the move-by-move log, including thought process and thinking time.

## How to Run a Match

### 1. Define your LLM Agent
Edit `arena.py` (or create a new script) to instantiate `LLMReActAgent` with a real LLM callable.

Example using OpenAI:

```python
import os
from openai import OpenAI
from agents import LLMReActAgent
from arena import BulletChessArena
import chess

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

def gpt_4o_callable(prompt):
    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7
    )
    return response.choices[0].message.content

# Create Agents
white_agent = LLMReActAgent(chess.WHITE, "GPT-4o", gpt_4o_callable)
black_agent = LLMReActAgent(chess.BLACK, "GPT-4o-Mini", gpt_4o_mini_callable)

# Run Arena
arena = BulletChessArena(white_agent, black_agent)
arena.play_match()
arena.save_transcript("gpt4_vs_mini.json")
```

### 2. Run the script
```bash
python arena.py
```

## Research Features

-   **Time Perception**: The prompt explicitly gives the agent the "Time Remaining".
-   **ReAct Trace**: The agent must output "Thought: ... Action: ...". This is captured in the transcript.
-   **Real-Time Clock**: The time the LLM takes to generate a token is deducted from its game clock. If it thinks too long, it loses on time.

## Customization

-   **Prompt Engineering**: Modify `LLMReActAgent.think` in `agents.py` to change how the board and time are presented to the LLM.
-   **Time Control**: The environment is strictly 1+0 (Bullet).

## Replayer

You can visualize the match and the "flow of thought" using the included Replayer GUI.

```bash
python replayer.py match_transcript.json
```

**Features:**
-   **Real-Time Simulation**: The replayer waits exactly as long as the LLM took to think.
-   **Thought Streaming**: The "Internal Thought" text is typed out character-by-character, synchronized with the thinking duration.
-   **Visuals**: See the board, the time remaining, and the thought process in one window.
