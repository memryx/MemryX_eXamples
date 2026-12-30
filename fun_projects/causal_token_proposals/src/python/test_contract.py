# SPDX-License-Identifier: MIT
"""No hardware, checkpoint or network is required by these unit tests."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from core import validate_target
from features import COPY, OTHER, features, ngram, predict_ids
from mx3 import Accelerator, check
from proposer import qualify

FIXTURE = Path(__file__).resolve().parents[2] / "assets/contract.json"


class Contract(unittest.TestCase):
    def test_feature_layout(self):
        data = json.loads(FIXTURE.read_text())
        h = np.arange(2560, dtype=np.float32) % 7 - 3
        x = features(data["prefix"], h)
        self.assertEqual(x.shape, (768,))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(hashlib.sha256(x.tobytes()).hexdigest(), data["feature_sha256_le"])
        for bad in [np.zeros(2559), np.full(2560, np.nan), None]:
            with self.assertRaises(ValueError):
                features(data["prefix"], bad)

    def test_copy_abstention_and_ties(self):
        data = json.loads(FIXTURE.read_text())
        copy, order = ngram(data["copy_test"])
        self.assertEqual(order, 2)
        self.assertEqual(copy, data["copy_answer"])
        z = np.zeros((3, 256), dtype=np.float32)
        z[[0, 1, 2], [0, COPY, OTHER]] = 12
        self.assertEqual(predict_ids(z, [89], copy), [89, copy[1]])
        self.assertEqual(predict_ids(z, [89]), [89])
        z[0, OTHER] = 13
        self.assertEqual(predict_ids(z, [89], copy), [])
        z[0, 1] = np.nan
        with self.assertRaises(ValueError):
            predict_ids(z, [89], copy)

    def test_reject_unknown_model(self):
        with self.assertRaises(ValueError):
            validate_target({"files": {"tokenizer.json": "other"}})

    def test_failed_device_stops(self):
        check(0)
        for code in range(1, 10):
            with self.assertRaises(RuntimeError):
                check(code)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            Accelerator(None, FIXTURE, "0" * 64)

    def test_calibration_blocks_wrong_mapping(self):
        with TemporaryDirectory() as d:
            path = Path(d)
            x = np.ones((64, 768), dtype=np.float32)
            np.save(path / "probe_inputs.npy", x)
            np.save(path / "probe_reference.npy", x)
            with self.assertRaisesRegex(ValueError, "Unexpected model"):
                qualify(path, lambda row: -row)


if __name__ == "__main__":
    unittest.main()
