#!/usr/bin/env bash
set -euo pipefail

python -m pip uninstall optimum optimum-intel openvino openvino-genai nncf -y || true
python -m pip install --pre -U openvino-genai openvino openvino-tokenizers nncf \
  --extra-index-url https://storage.openvinotoolkit.org/simple/wheels/nightly
python -m pip install 'git+https://github.com/openvinotoolkit/optimum-intel.git'
python -m pip install 'transformers>=4.51.3' torch huggingface_hub
