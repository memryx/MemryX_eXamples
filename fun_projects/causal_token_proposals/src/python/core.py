# SPDX-License-Identifier: MIT
"""Common fixed-shape contract and artifact identity helpers."""

import hashlib
import json
from pathlib import Path

WIDTH, HEADS, CLASSES = 768, 3, 256
PROFILE = "mx3_causal_subdraft_3x256_v1"
QWEN_TOK = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"
QWEN_PIN = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QWEN_SHARDS = (
    "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
)


def validate_target(target):
    files = target["files"]
    token = files["tokenizer.json"]
    if token == QWEN_TOK and target["revision"] == QWEN_PIN:
        if (
            tuple(files.get(f"model.safetensors-{i:05d}-of-00002.safetensors") for i in (1, 2))
            == QWEN_SHARDS
        ):
            return QWEN_TOK, 2560
    raise ValueError("unrecognized training target")


def sha(path):
    with open(path, "rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=True, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
