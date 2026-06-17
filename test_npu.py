from __future__ import annotations

import os
from pathlib import Path

from openvino_genai import LLM
from transformers import AutoTokenizer


MODEL_PATH = Path(os.environ.get("OUTPUT_MODEL_DIR", "./qwen3-4b-npu-int4-static"))
EXPECTED_HIDDEN_SIZE = int(os.environ.get("EXPECTED_HIDDEN_SIZE", "2560"))
PROMPT = os.environ.get("PROMPT", "masterpiece, best quality, 1girl")


def require_export_artifacts(model_path: Path) -> None:
    required = [
        "openvino_model.xml",
        "openvino_model.bin",
        "openvino_tokenizer.xml",
        "openvino_tokenizer.bin",
    ]
    missing = [name for name in required if not (model_path / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required OpenVINO artifacts in {model_path}: {missing}")

    cache_files = list(model_path.rglob("*.mdl")) + list(model_path.rglob("*.msc"))
    if not cache_files:
        raise FileNotFoundError(f"Missing NPU precompiled cache artifacts (*.mdl/*.msc) in {model_path}")


def main() -> None:
    require_export_artifacts(MODEL_PATH)

    llm = LLM(str(MODEL_PATH), "NPU")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)

    inputs = tok(PROMPT, return_tensors="pt")
    pipe = llm.get_pipeline()
    infer_result = pipe.infer(
        {
            "input_ids": inputs["input_ids"].numpy(),
            "attention_mask": inputs["attention_mask"].numpy(),
        },
        output_hidden_states=True,
    )

    last_hidden = infer_result.hidden_states[-1]
    if len(last_hidden.shape) != 3 or last_hidden.shape[-1] != EXPECTED_HIDDEN_SIZE:
        raise RuntimeError(
            f"Unexpected last_hidden_state shape {last_hidden.shape}; "
            f"expected [1, seq_len, {EXPECTED_HIDDEN_SIZE}]"
        )

    print("✅ NPU加载成功，文本嵌入shape：", last_hidden.shape)
    print("✅ 适配Z-Image绘图")


if __name__ == "__main__":
    main()
