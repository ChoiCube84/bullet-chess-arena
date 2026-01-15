from huggingface_hub import hf_hub_download

# We use the standard LLaVA 1.5 7B GGUF
REPO = "mys/ggml_llava-v1.5-7b"

print("Downloading LLaVA Model (Q4_K)... ~4GB")
hf_hub_download(repo_id=REPO, filename="ggml-model-q4_k.gguf", local_dir="models")

print("Downloading LLaVA Projector (mmproj)... ~600MB")
hf_hub_download(repo_id=REPO, filename="mmproj-model-f16.gguf", local_dir="models")

print("Done.")
