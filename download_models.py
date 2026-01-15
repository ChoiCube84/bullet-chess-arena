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


# Model 1: Llama-3.2-1B-Instruct-GGUF (Fastest modern small model)
# Using unsloth quantization or similar reliable source
download_model(
    repo_id="unsloth/Llama-3.2-1B-Instruct-GGUF",
    filename="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
)

# Model 2: Qwen2.5-1.5B-Instruct-GGUF (Excellent reasoning for size)
download_model(
    repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
)
