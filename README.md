# Bullet Chess Arena

Bullet Chess Arena is a research runner for measuring whether language agents
can trade move quality against the real time consumed by inference, tool use,
and output handling.

The arena contains no chess engine and does not provide engine advice to an
agent. Chess rules, clocks, observations, and outcomes come from
[`gym-bullet-chess 0.1.0`](https://pypi.org/project/gym-bullet-chess/0.1.0/).
Its source is maintained in the
[`gym-bullet-chess` repository](https://github.com/ChoiCube84/gym-bullet-chess).
Elo is derived from append-only game records rather than treated as the source
of truth.

## Design

```text
ModelBackend -> Harness -> Agent
                         |
Scheduler -> MatchRunner -> gym-bullet-chess
                         |
                    JSONL GameStore -> Elo replay
```

- A backend runs an open-weight model locally.
- A harness defines how a position becomes a prompt and how a response becomes
  an action. ReAct, Reflex, time-aware switching, vision ReAct, and a
  vision-to-reflex time-aware harness are built in.
- `MatchRunner` measures only agent-side work with `perf_counter_ns()` and calls
  `step_timed()`.
- Invalid output is submitted as an illegal action and loses the game. It is
  never replaced by a random legal move.
- Games are sequential by default. Paired games exchange colors while keeping
  the opening and seed fixed.
- Ratings are separated by time control and can be rebuilt from raw JSONL.

## Development install

The renewed environment is installed from PyPI; a sibling repository checkout
is not required:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The project metadata pins `gym-bullet-chess==0.1.0` for reproducible
environment behavior.

## Models

The curated catalog in `models/catalog.toml` is dated 2026-07-27. It contains
only open-weight models and never recommends more than two 48 GB GPUs for one
model:

| Preset | Input capability | Starting allocation |
| --- | --- | ---: |
| Qwen3.5-9B | text + vision | 1 GPU |
| Qwen3.6-27B | text + vision | 2 GPUs |
| Qwen3.6-35B-A3B | text + vision, MoE | 2 GPUs |
| Qwen3-VL-8B-Instruct | text + vision | 1 GPU |
| Qwen3-8B | text | 1 GPU |
| Mistral Small 3.1 24B | text + vision | 2 GPUs |
| DeepSeek-R1-Distill-Qwen-14B | text | 1 GPU |
| DeepSeek-R1-Distill-Qwen-32B | text | 2 GPUs |
| Gemma 3 12B IT | text + vision | 1 GPU |

These allocations are conservative engineering starting points for BF16 and
an 8K context on A6000 48 GB cards, not measured guarantees. KV cache, engine
version, quantization, and concurrency change peak memory. Run a one-game
preflight and inspect GPU memory before a tournament.

Catalog inspection and explicit, revision-pinned downloads are separate from
running a game:

```bash
python -m pip install -e ".[models]"
bullet-chess-arena catalog
bullet-chess-arena download-models \
  --model qwen3.5-9b --model qwen3-8b
bullet-chess-arena verify-models
```

The download command resolves the repository commit and writes SHA-256 hashes
for every local file to `models/models.lock.json`. The arena never downloads a
model implicitly during a game.

## Running without Slurm

There are two supported process modes.

For model servers already started by the user or another cluster facility,
copy `configs/example.toml`, set the OpenAI-compatible endpoints, and run:

```bash
bullet-chess-arena validate-config --config configs/example.toml
bullet-chess-arena run --config configs/example.toml
bullet-chess-arena leaderboard --games data/games.jsonl
```

For a cluster with no scheduler, install vLLM in the cluster environment,
download the selected models, review the device numbers and commands in
`configs/managed-vllm.toml`, then run:

```bash
bullet-chess-arena validate-config --config configs/managed-vllm.toml
bullet-chess-arena run --config configs/managed-vllm.toml
```

With `manage_servers = true`, the arena:

1. starts only the two servers participating in the current color-paired
   matchup;
2. gives each process its configured `CUDA_VISIBLE_DEVICES` value;
3. waits for the loopback health endpoint before starting either game;
4. preserves server logs under `data/server-logs/`; and
5. terminates owned process groups after the paired games or after an error.

No Slurm command or daemon is involved. Opponents must have disjoint GPU lists,
and each model is hard-limited to two GPUs. Commands are passed directly to the
process launcher without a shell. Managed endpoints must be loopback HTTP.
`CUDA_VISIBLE_DEVICES` is process isolation, not a cluster-wide reservation.
Coordinate the selected physical device numbers with the cluster operator or
the site's existing allocation mechanism before launch.


The OpenAI-compatible backend works with locally operated vLLM, SGLang, or
another compatible server. The direct `llama_cpp` backend supports text GGUF
models loaded in-process; direct multimodal llama.cpp is deliberately rejected
until its image projector and chat-template details can be recorded safely.

## Harness extension

Backends perform generation, harnesses own prompt/parse policy, and agents join
the two. A new time-sense policy normally implements the `Harness` protocol and
is registered in `AgentConfig.build_harness`; environment timing and storage do
not need to change. `react`, `reflex`, `time_aware`, `vision_react`, and
`vision_time_aware` are currently registered.

Board PNG encoding happens inside `choose_move`, so visual preprocessing is
charged to the acting player's clock. In `vision_time_aware`, the agent switches
to the short text-only reflex prompt at the configured remaining-time threshold.
## Verification scope

The test suite uses scripted agents, a tiny local HTTP process, and the renewed
gym environment. It does not download weights or initialize CUDA. A real-model
preflight on the target cluster is still required because this development
machine has no usable GPU.


## Research invariants

1. Inference, harness work, tool calls, network waits, and internal retries are
   charged to the player.
2. Arena bookkeeping and persistence are not charged.
3. `info["outcome"]`, not reward, determines the result.
4. Raw games and move traces are immutable evidence; Elo is reproducible
   derived state.
5. Different time controls never share an Elo pool.
6. Participant code must not call Stockfish or another chess engine.
