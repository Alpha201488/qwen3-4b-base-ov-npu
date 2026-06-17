#!/usr/bin/env bash
set -euo pipefail

SOURCE_MODEL_DIR="${SOURCE_MODEL_DIR:-./qwen3-4b-base}"
OUTPUT_MODEL_DIR="${OUTPUT_MODEL_DIR:-./qwen3-4b-npu-int4-static}"
MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-1024}"
EXPORT_SCRIPT="${EXPORT_SCRIPT:-./export_model.py}"
EXPORT_SCRIPT_URL="${EXPORT_SCRIPT_URL:-https://raw.githubusercontent.com/openvinotoolkit/model_server/releases/2026/0/demos/common/export_models/export_model.py}"

if [[ ! -f "$EXPORT_SCRIPT" ]]; then
  curl -L -o "$EXPORT_SCRIPT" "$EXPORT_SCRIPT_URL"
fi

python "$EXPORT_SCRIPT" text_generation \
  --source_model "$SOURCE_MODEL_DIR" \
  --model_repository_path "$OUTPUT_MODEL_DIR" \
  --tools_model_type qwen3 \
  --target_device NPU \
  --weight-format int4 \
  --sym \
  --group-size 128 \
  --max_prompt_len "$MAX_PROMPT_LEN" \
  --overwrite_models
