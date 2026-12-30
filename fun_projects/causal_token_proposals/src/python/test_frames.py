# SPDX-License-Identifier: MIT
"""Exercise archive handling with an explicit unit fixture. No device requests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from frames import Capture, Replay, load, save


class Archives(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        self.packet, self.record = d / "frames.npz", d / "result.npz"
        self.card = dict(
            hashes={"proposer.onnx": "fixture"},
            tokenizer_sha256="fixture",
            shortlist=list(range(254)),
        )
        self.ids = [97, 14, 3, 11]
        self.state = np.ones(2560, np.float32)
        request = Capture(self.cpu, self.card)
        self.proposal = request(self.ids, self.state)
        digest = request.finish(self.packet)
        self.frames = load(self.packet, digest, ["x", "prefixes", "contract"])
        self.sha = save(
            self.record, **self.frames, y=self.cpu(None)[None], dfp="fixture", source=digest
        )

    @staticmethod
    def cpu(_):
        y = np.zeros((3, 256), np.float32)
        y[:, 12] = 5
        return y.ravel()

    def replay(self):
        return Replay(self.record, self.sha, self.card, self.cpu)

    def test_exact_once(self):
        r = self.replay()
        with self.assertRaisesRegex(ValueError, "Unused"):
            r.finish()
        self.assertEqual(r(self.ids, self.state), self.proposal)
        self.assertEqual(r.finish()["consumed"], 1)
        self.assertFalse(r.finish()["live_device"])
        with self.assertRaisesRegex(ValueError, "order"):
            r(self.ids, self.state)

    def test_reject_prefix_and_feature_drift(self):
        r = self.replay()
        # Same final three IDs, different earlier history.
        with self.assertRaisesRegex(ValueError, "prefix"):
            r([32, *self.ids[1:]], self.state)
        with self.assertRaisesRegex(ValueError, "Feature"):
            r(self.ids, -self.state)
        self.assertEqual(r.next_index, 0)

    def test_reject_changed_artifact_and_table(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            Replay(self.record, "0" * 64, self.card, self.cpu)
        self.card["shortlist"].reverse()
        with self.assertRaisesRegex(ValueError, "head"):
            self.replay()

    def test_reject_score_drift(self):
        with self.assertRaisesRegex(ValueError, "Scores"):
            Replay(self.record, self.sha, self.card, lambda x: -self.cpu(x))
        f = self.record.with_name("bad.npz")
        digest = save(f, **self.frames, y=np.full((1, 768), np.nan, np.float32), dfp="", source="")
        with self.assertRaisesRegex(ValueError, "FP32"):
            Replay(f, digest, self.card, self.cpu)


if __name__ == "__main__":
    unittest.main()
