import argparse
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download


# Map local filenames (as used in agents.json) to HuggingFace sources.
# Update/extend as you add agents.
HF_SOURCES: dict[str, tuple[str, str]] = {
    # Local LLMs
    "Llama-3.2-3B-Instruct-Q4_K_M.gguf": (
        "bartowski/Llama-3.2-3B-Instruct-GGUF",
        "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
    ),
    "qwen2.5-3b-instruct-q4_k_m.gguf": (
        "bartowski/Qwen2.5-3B-Instruct-GGUF",
        "qwen2.5-3b-instruct-q4_k_m.gguf",
    ),
    # Larger LLMs (cluster)
    "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf": (
        "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF",
        "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
    ),
    "Qwen2.5-7B-Instruct-Q4_K_M.gguf": (
        "bartowski/Qwen2.5-7B-Instruct-GGUF",
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    ),
    # ChessGPT
    "chessgpt-chat-v1.Q4_K.gguf": (
        "mav23/chessgpt-chat-v1-GGUF",
        "chessgpt-chat-v1.Q4_K.gguf",
    ),
    # LLaVA v1.5 (example VLM)
    "ggml-model-q4_k.gguf": (
        "mys/ggml_llava-v1.5-7b",
        "ggml-model-q4_k.gguf",
    ),
    "mmproj-model-f16.gguf": (
        "mys/ggml_llava-v1.5-7b",
        "mmproj-model-f16.gguf",
    ),
}


def download(repo_id: str, filename: str, out_dir: Path) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(out_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )


def main() -> int:
    p = argparse.ArgumentParser(description="Download models required by agents.json")
    p.add_argument("--agents", default="agents.json", help="Path to agents.json")
    p.add_argument("--models-dir", default="models", help="Where to store GGUF/mmproj")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be downloaded, then exit",
    )
    p.add_argument(
        "--include-vlm",
        action="store_true",
        help="Also download VLM model+mmproj if referenced",
    )
    args = p.parse_args()

    agents_path = Path(args.agents)
    models_dir = Path(args.models_dir)

    data = json.loads(agents_path.read_text())
    if not isinstance(data, dict):
        raise SystemExit("agents.json root must be an object")

    needed: set[str] = set()
    for _, cfg in data.items():
        if not isinstance(cfg, dict):
            continue
        if cfg.get("disabled"):
            continue

        atype = cfg.get("type")
        if atype == "llm":
            model = cfg.get("model")
            if isinstance(model, str) and model:
                needed.add(os.path.basename(model))
        elif atype == "chessgpt":
            model_id = cfg.get("model_id")
            if isinstance(model_id, str) and model_id:
                needed.add(os.path.basename(model_id))
        elif atype == "vlm" and args.include_vlm:
            model = cfg.get("model")
            if isinstance(model, str) and model:
                needed.add(os.path.basename(model))
            mmproj = cfg.get("mmproj_model") or cfg.get("mmproj")
            if isinstance(mmproj, str) and mmproj:
                needed.add(os.path.basename(mmproj))

    if not needed:
        print("No local models referenced in agents.json.")
        return 0

    missing = [f for f in sorted(needed) if f not in HF_SOURCES]
    if missing:
        print("Missing HF_SOURCES entries for:")
        for f in missing:
            print(" -", f)
        print("Edit cluster_download_models.py to add repo/filename mappings.")
        return 2

    if args.dry_run:
        for f in sorted(needed):
            repo_id, remote_name = HF_SOURCES[f]
            print(f"Would download {f} from {repo_id} ({remote_name})")
        return 0

    for f in sorted(needed):
        repo_id, remote_name = HF_SOURCES[f]
        print(f"Downloading {f} from {repo_id} ({remote_name})")
        path = download(repo_id, remote_name, models_dir)
        print("  ->", path)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
