import argparse
import os
import requests
from huggingface_hub import hf_hub_download

MODELS_DIR = "models"
ASSET_DIR = "assets/pieces"


def download_assets():
    """Downloads chess piece images for the board renderer."""
    print("Downloading chess pieces...")
    os.makedirs(ASSET_DIR, exist_ok=True)

    pieces = ["p", "n", "b", "r", "q", "k"]
    colors = ["w", "b"]

    for color in colors:
        for piece in pieces:
            filename = f"{color}{piece}.png"
            # Using chess.com CDN for reliable high-quality PNGs
            url = f"https://images.chesscomfiles.com/chess-themes/pieces/neo/150/{color}{piece}.png"
            save_path = os.path.join(ASSET_DIR, filename)

            if os.path.exists(save_path):
                print(f"  - {filename} already exists.")
                continue

            try:
                r = requests.get(url)
                if r.status_code == 200:
                    with open(save_path, "wb") as f:
                        f.write(r.content)
                    print(f"  - Downloaded {filename}")
                else:
                    print(f"  - Failed to download {url}: {r.status_code}")
            except Exception as e:
                print(f"  - Error downloading {filename}: {e}")


def download_file(repo_id, filename, description):
    """Helper to download a file from Hugging Face."""
    print(f"\nDownloading {description}...")
    print(f"  Repo: {repo_id}")
    print(f"  File: {filename}")

    os.makedirs(MODELS_DIR, exist_ok=True)

    try:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=MODELS_DIR,
            local_dir_use_symlinks=False,
        )
        print(f"  -> Saved to: {path}")
    except Exception as e:
        print(f"  -> Error: {e}")


def download_llms():
    """Downloads standard LLMs (Llama-3.2, Qwen2.5)."""
    download_file(
        repo_id="unsloth/Llama-3.2-1B-Instruct-GGUF",
        filename="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        description="Llama-3.2-1B (Fast, Standard)",
    )
    download_file(
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        description="Qwen2.5-1.5B (Strong Reasoning)",
    )


def download_chessgpt():
    """Downloads the specialized ChessGPT model."""
    download_file(
        repo_id="mav23/chessgpt-chat-v1-GGUF",
        filename="chessgpt-chat-v1.Q4_K.gguf",
        description="ChessGPT-3B (Specialized Chess Model)",
    )


def download_vlm():
    """Downloads LLaVA VLM model and projector."""
    repo = "mys/ggml_llava-v1.5-7b"
    download_file(repo, "ggml-model-q4_k.gguf", "LLaVA v1.5 7B Model")
    download_file(repo, "mmproj-model-f16.gguf", "LLaVA Projector")


def main():
    parser = argparse.ArgumentParser(
        description="Bullet Chess Arena - Download Utility"
    )
    parser.add_argument("--all", action="store_true", help="Download everything")
    parser.add_argument(
        "--assets", action="store_true", help="Download board assets (images)"
    )
    parser.add_argument(
        "--llm", action="store_true", help="Download standard LLMs (Llama, Qwen)"
    )
    parser.add_argument("--chessgpt", action="store_true", help="Download ChessGPT")
    parser.add_argument(
        "--vlm", action="store_true", help="Download Vision Models (LLaVA)"
    )

    args = parser.parse_args()

    # If no arguments provided, print help
    if not any(vars(args).values()):
        parser.print_help()
        return

    if args.all or args.assets:
        download_assets()

    if args.all or args.llm:
        download_llms()

    if args.all or args.chessgpt:
        download_chessgpt()

    if args.all or args.vlm:
        download_vlm()


if __name__ == "__main__":
    main()
