#!/usr/bin/env bash
set -euo pipefail

HF_MODEL_ID="${HF_MODEL_ID:-Qwen/Qwen3-4B-Base}"
SOURCE_MODEL_DIR="${SOURCE_MODEL_DIR:-./qwen3-4b-base}"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

model_id = os.environ.get("HF_MODEL_ID", "Qwen/Qwen3-4B-Base")
target = os.environ.get("SOURCE_MODEL_DIR", "./qwen3-4b-base")
print(f"Downloading original weights from {model_id} to {target}")
snapshot_download(
    repo_id=model_id,
    local_dir=target,
    local_dir_use_symlinks=False,
    resume_download=True,
)
print("Download complete")
PY
