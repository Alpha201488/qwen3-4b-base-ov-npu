# Qwen3-4B-Base OpenVINO NPU INT4 Static Export

This repository contains a reproducible workflow for converting **Qwen/Qwen3-4B-Base** original Hugging Face weights into an Intel NPU-ready OpenVINO model package.

The workflow intentionally uses the OpenVINO Model Server `export_model.py text_generation` path with `--target_device NPU`, because the regular `optimum-cli export openvino` path only constrains outer inputs and does not apply the NPU graph-rewrite fixes required by Qwen3 RoPE, RMSNorm, and embedding internals.

## What the export produces

A successful run writes `./qwen3-4b-npu-int4-static` with at least:

- `openvino_model.xml`
- `openvino_model.bin`
- `openvino_tokenizer.xml`
- `openvino_tokenizer.bin`
- NPU precompiled cache files such as `.mdl` and `.msc`

The validation script loads the model on `NPU`, requests hidden states, and checks that the final hidden state has hidden size `2560`, making it suitable for Z-Image text-encoder integration.

## Requirements

- Linux host with Intel NPU device and drivers available to OpenVINO
- Python 3.10+
- Git and curl
- Enough disk space for the source model, exported OpenVINO model, and NPU cache artifacts
- Hugging Face access configured if your environment requires authentication

## Quick start

Run the complete workflow:

```bash
./scripts/run_all.sh
```

Or run each step explicitly:

```bash
./scripts/prepare_env.sh
./scripts/download_model.sh
./scripts/export_qwen3_npu.sh
python test_npu.py
```

## Critical export settings

The export script hard-codes the required NPU-safe settings:

- `text_generation` task only
- `--tools_model_type qwen3`
- `--target_device NPU`
- `--weight-format int4`
- `--sym`
- `--group-size 128`
- `--max_prompt_len 1024`

Do **not** replace this with `optimum-cli export openvino`, `feature-extraction`, int8 quantization, or asymmetric quantization.

## Custom paths

The scripts support environment-variable overrides:

```bash
SOURCE_MODEL_DIR=./qwen3-4b-base \
OUTPUT_MODEL_DIR=./qwen3-4b-npu-int4-static \
HF_MODEL_ID=Qwen/Qwen3-4B-Base \
MAX_PROMPT_LEN=1024 \
./scripts/run_all.sh
```

## Validation

After export, run:

```bash
python test_npu.py
```

Expected output includes:

```text
✅ NPU加载成功，文本嵌入shape： (1, seq_len, 2560)
✅ 适配Z-Image绘图
```
