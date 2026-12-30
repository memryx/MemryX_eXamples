# SPDX-License-Identifier: MIT
"""Optional two-host evaluation. Keep local activations and scores private."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from core import WIDTH, sha
from features import features, ngram, predict_ids
from mx3 import Accelerator


def check(test, message):
    if not test:
        raise ValueError(message)


def prefix_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<u4").tobytes()).hexdigest()


def identity(card):
    return dict(
        onnx=card["hashes"]["proposer.onnx"],
        tokenizer=card["tokenizer_sha256"],
        shortlist=hashlib.sha256(np.asarray(card["shortlist"], dtype="<u4").tobytes()).hexdigest(),
    )


def save(path, **arrays):
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    return sha(path)


def load(path, expected, keys):
    check(sha(path) == expected.lower(), "Wrong archive digest")
    with np.load(path, allow_pickle=False) as z:
        check(set(z.files) == set(keys), "Wrong archive type")
        data = {k: z[k] for k in keys}
    x, prefixes = data["x"], data["prefixes"]
    check(1 <= len(x) <= 2048 and prefixes.shape == (len(x),), "Invalid row count")
    check(prefixes.dtype == np.dtype("<U64"), "Invalid prefix digests")
    for k in {"x", "y"}.intersection(data):
        a = data[k]
        check(
            a.dtype == np.dtype("<f4") and a.shape == (len(x), WIDTH) and np.isfinite(a).all(),
            "Invalid FP32 matrix",
        )
    return data


class Capture:
    """Record only CPU-head calls from an otherwise ordinary reference run."""

    def __init__(self, cpu, card):
        self.cpu, self.card = cpu, card
        self.rows, self.prefixes = [], []

    def __call__(self, ids, hidden):
        x = features(ids, hidden)
        self.rows.append(x)
        self.prefixes.append(prefix_digest(ids))
        return predict_ids(self.cpu(x), self.card["shortlist"], ngram(ids)[0])

    def finish(self, path):
        return save(
            path,
            x=np.stack(self.rows),
            prefixes=np.array(self.prefixes),
            contract=json.dumps(identity(self.card), sort_keys=True),
        )


class Replay:
    """A recording is never a live device or evidence of its own provenance."""

    def __init__(self, path, digest, card, cpu):
        data = load(path, digest, ["x", "y", "prefixes", "contract", "dfp", "source"])
        check(json.loads(data["contract"].item()) == identity(card), "Wrong head")
        self.x, self.y = data["x"], data["y"]
        self.prefixes, self.table = data["prefixes"], card["shortlist"]
        self.next_index = 0
        ref = np.stack([cpu(x) for x in self.x])
        cos = (ref * self.y).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(self.y, axis=1))
        matches = ref.reshape(-1, 256).argmax(-1) == self.y.reshape(-1, 256).argmax(-1)
        check(np.min(cos) > 0.98 and matches.mean() >= 0.9, "Scores differ from reference")
        self.info = dict(
            live_device=False,
            recording=digest.lower(),
            dfp=data["dfp"].item(),
            source=data["source"].item(),
            frames=len(self.x),
            top1=int(matches.sum()),
            timing="Offline replay excludes device and transfer time",
        )

    def __call__(self, ids, hidden):
        i = self.next_index
        check(i < len(self.x) and prefix_digest(ids) == self.prefixes[i], "Wrong prefix or order")
        check(features(ids, hidden).tobytes() == self.x[i].tobytes(), "Feature drift")
        self.next_index += 1
        return predict_ids(self.y[i], self.table, ngram(ids)[0])

    def finish(self):
        check(self.next_index == len(self.x), "Unused scores")
        return dict(self.info, consumed=self.next_index)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("capture", "recording"):
        p.add_argument(k, type=Path)
    for k in ("bridge", "dfp", "onnx"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--capture-sha256", required=True)
    p.add_argument("--dfp-sha256", required=True)
    a = p.parse_args()
    check(not a.recording.exists(), "Use a new recording")
    frames = load(a.capture, a.capture_sha256, ["x", "prefixes", "contract"])
    check(json.loads(frames["contract"].item())["onnx"] == sha(a.onnx), "Wrong ONNX source")
    device = Accelerator(a.bridge, a.dfp, a.dfp_sha256)
    try:
        y = np.stack([device(x) for x in frames["x"]])
    finally:
        device.close()
    digest = save(
        a.recording, **frames, y=y, dfp=device.identity["dfp"], source=a.capture_sha256.lower()
    )
    print(
        json.dumps(
            dict(
                recording=digest,
                completed=len(y),
                closed=True,
                sdk=device.identity,
                frame_ms=device.times_ms,
                input=a.capture_sha256.lower(),
            )
        )
    )


if __name__ == "__main__":
    main()
