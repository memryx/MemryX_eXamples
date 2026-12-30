# SPDX-License-Identifier: MIT
"""Tiny CPU fixture exercises alignment, batching, truncation and length guards."""

import unittest
import numpy as np
import torch
from capture_qwen import capture_batch
import test_qwen_mtp as fixture


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.tiny = fixture.Tests()
        self.tiny.setUp()
        self.group = [
            ("train", "train-a", self.tiny.prompt),
            ("train", "train-b", [7, 8, 1, 2, 3]),
        ]

    @torch.inference_mode()
    def test_causal_alignment(self):
        runner = self.tiny.runner
        run = list(capture_batch(runner, self.group, -1, 6))
        self.assertEqual(len(run), 2)
        for (row, states), (split, name, prefix) in zip(run, self.group, strict=True):
            self.assertEqual((row["split"], row["example"], row["prefix"]), (split, name, prefix))
            self.assertEqual(states.shape, (6, 32))
            self.assertEqual(states.dtype, np.float32)
            # Recreate each state without the answer token. This checks that
            # storing state j and pairing it with answer[j] is causal.
            for j, t in enumerate(row["answer"]):
                prior = runner._tensor(prefix + row["answer"][:j])
                h = runner.target(input_ids=prior, use_cache=False).last_hidden_state[0, -1]
                torch.testing.assert_close(h, torch.from_numpy(states[j]))
                self.assertEqual(int(runner.logits(h).argmax()), t)
        eos = run[0][0]["answer"][0]
        early = list(capture_batch(runner, self.group, eos, 6))
        self.assertEqual(early[0][0]["answer"], [eos])
        np.testing.assert_array_equal(early[0][1], run[0][1][:1])

    def test_mixed_lengths_are_rejected(self):
        with self.assertRaises(ValueError):
            list(capture_batch(self.tiny.runner, self.group + [("train", "x", [1])], -1, 4))


if __name__ == "__main__":
    unittest.main()
