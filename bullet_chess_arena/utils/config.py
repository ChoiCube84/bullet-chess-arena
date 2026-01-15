import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# Available Models
LLAMA_3_2_1B = os.path.join(MODELS_DIR, "Llama-3.2-1B-Instruct-Q4_K_M.gguf")
QWEN_2_5_1_5B = os.path.join(MODELS_DIR, "qwen2.5-1.5b-instruct-q4_k_m.gguf")

# VLM Models
VLM_MODEL = os.path.join(MODELS_DIR, "ggml-model-q4_k.gguf")
MMPROJ_MODEL = os.path.join(MODELS_DIR, "mmproj-model-f16.gguf")

# Defaults
DEFAULT_WHITE_MODEL = LLAMA_3_2_1B
DEFAULT_BLACK_MODEL = QWEN_2_5_1_5B
