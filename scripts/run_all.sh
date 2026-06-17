#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

"$SCRIPT_DIR/prepare_env.sh"
"$SCRIPT_DIR/download_model.sh"
"$SCRIPT_DIR/export_qwen3_npu.sh"
python test_npu.py
