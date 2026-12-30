# SPDX-License-Identifier: MIT
"""Translate between a committed Qwen prefix and three 256-way class rankings."""

import json
from pathlib import Path

import numpy as np

from core import QWEN_TOK, WIDTH, PROFILE, sha, validate_target
from features import features, ngram, predict_ids


def read_bundle(folder):
    root = Path(folder)
    card = json.loads((root / "model.json").read_text())
    table = card["shortlist"]
    if (
        card["profile"] != PROFILE
        or card["mode"] != "hidden"
        or card["adapter"] != "causal_v1"
        or card["tokenizer_sha256"] != QWEN_TOK
        or card["state_width"] != 2560
        or validate_target(card["target"]) != (QWEN_TOK, 2560)
        or len(table) != 254
        or len(set(table)) != 254
        or any(type(t) is not int or not 0 <= t < 248320 for t in table)
    ):
        raise ValueError("Wrong checkpoint, adapter or token IDs")
    for name in ("weights.npz", "probe_inputs.npy", "probe_reference.npy", "proposer.onnx"):
        if sha(root / name) != card["hashes"][name]:
            raise ValueError(f"Changed file {name}")
    return card


class Reference:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as arrays:
            self.layers = [(arrays[f"W{i}"], arrays[f"b{i}"]) for i in range(3)]
        for (w, b), shape in zip(self.layers, [(WIDTH, 256), (256, 192), (192, WIDTH)]):
            if (
                w.shape != shape
                or b.shape != shape[1:]
                or w.dtype != np.float32
                or b.dtype != np.float32
            ):
                raise ValueError("Wrong layer")

    def __call__(self, x):
        for i, (w, b) in enumerate(self.layers):
            x = x @ w + b
            if i < 2:
                np.maximum(x, 0, out=x)
        return x


def qualify(root, backend):
    inputs, reference = (
        np.load(root / f"probe_{k}.npy", allow_pickle=False) for k in ("inputs", "reference")
    )
    if inputs.shape != (64, WIDTH) or reference.shape != inputs.shape:
        raise ValueError("Invalid calibration data")
    actual = np.stack([backend(row) for row in inputs])
    a = reference.reshape(-1, 256).argmax(-1)
    b = actual.reshape(-1, 256).argmax(-1)
    agreement = float(np.mean(a == b))
    cos = (reference * actual).sum(1) / (
        np.linalg.norm(reference, axis=1) * np.linalg.norm(actual, axis=1)
    )
    if not (np.isfinite(actual).all() and np.min(cos) >= 0.98 and agreement >= 0.90):
        raise ValueError("Unexpected model outputs on held-out calibration inputs")
    return dict(frames=len(inputs), class_agreement=agreement, cosine_min=float(cos.min()))


class Head:
    def __init__(self, backend, card):
        self.backend = backend
        self.table = card["shortlist"]

    def __call__(self, ids, hidden):
        x = features(ids, hidden)
        return predict_ids(self.backend(x), self.table, ngram(ids)[0])
