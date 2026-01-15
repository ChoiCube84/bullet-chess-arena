import os
from huggingface_hub import hf_hub_download


def download_model(repo_id, filename):
    print(f"Downloading {filename} from {repo_id}...")
    try:
        path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir="models")
        print(f"Downloaded to {path}")
        return path
    except Exception as e:
        print(f"Failed to download {filename}: {e}")
        return None


# Model 1: Qwen2.5-VL-7B-Instruct (The Sweet Spot for Logic)
download_model(
    repo_id="unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
    filename="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf",
)

# Model 2: Llama-3.1-8B-Instruct (Robust Instruction Following)
download_model(
    repo_id="MaziyarPanahi/Meta-Llama-3.1-8B-Instruct-GGUF",
    filename="Meta-Llama-3.1-8B-Instruct.Q4_K_M.gguf",
)
