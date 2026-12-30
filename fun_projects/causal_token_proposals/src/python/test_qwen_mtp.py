# SPDX-License-Identifier: MIT
"""Structural and parity tests only. Tiny random weights provide no quality evidence."""

import unittest

import numpy as np
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
from qwen_mtp import DraftCache, EmbeddedMTP, QwenRunner

torch.set_num_threads(2)


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(417)
        cfg = Qwen3_5TextConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=3,
            head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
            layer_types=["linear_attention", "linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            max_position_embeddings=128,
            tie_word_embeddings=True,
            eos_token_id=63,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [2, 1, 1],
            },
        )
        cfg._attn_implementation = "eager"
        self.base, self.mtp = Qwen3_5TextModel(cfg).eval(), EmbeddedMTP(cfg).eval()
        self.runner = QwenRunner(self.base, self.mtp)
        self.prompt = [7, 8, 32, 19, 20]

    @torch.inference_mode()
    def test_mtp_incremental_alignment_and_rollback(self):
        ids = self.runner._tensor(self.prompt)
        hidden = self.base(input_ids=ids, use_cache=False).last_hidden_state
        paired = self.runner._tensor(self.prompt[1:] + [4])
        whole = self.mtp(self.base, paired, hidden, DraftCache())
        cache = DraftCache()
        first = self.mtp(self.base, paired[:, :3], hidden[:, :3], cache)
        self.mtp(self.base, paired[:, :1], hidden[:, :1], cache)
        cache.crop(3)
        last = self.mtp(self.base, paired[:, 3:], hidden[:, 3:], cache)
        torch.testing.assert_close(torch.cat([first, last], dim=1), whole)

    def test_modes_and_rejection(self):
        target = self.runner.generate(self.prompt, 12, eos_ids=[])

        def propose(seq, h):
            self.assertEqual(tuple(h.shape), (32,))
            self.assertEqual(h.dtype, np.float32)
            self.assertEqual(seq[:5], self.prompt)
            self.assertEqual(seq[5:], target["token_ids"][: len(seq) - 5])
            seq.clear()  # isolation
            return [43, 42, 22]

        for mode in ("mtp", "cascade", "subdraft"):
            for depth in [2, 3]:
                result = self.runner.generate(
                    self.prompt,
                    12,
                    mode,
                    None if mode == "mtp" else propose,
                    eos_ids=[],
                    depth=depth,
                )
                self.assertEqual(result["token_ids"], target["token_ids"])
                self.assertEqual(result["target_calls"], 12)
                self.assertLessEqual(result["subdraft_accepted"], result["subdraft_forwarded"])
        with self.assertRaises(ValueError):
            self.runner.generate(self.prompt, 5, "cascade", lambda s, h: [-1])
        with self.assertRaises(ValueError):
            self.runner.generate(self.prompt, 5, "subdraft", lambda s, h: [64])
        one = self.runner.generate(self.prompt, 1)
        self.assertIsNone(one["rejection_rate"])
        self.assertEqual(one["target_calls"], 1)

    @torch.inference_mode()
    def test_partial_borrow_advances_state_before_third_prediction(self):
        # Manually advance the native head along a deliberately non-native second ID.
        hidden = self.base(input_ids=self.runner._tensor(self.prompt), use_cache=False).last_hidden_state
        bonus = self.runner._predict(hidden[:, -1:])[0]
        aligned = self.prompt[1:] + [bonus]
        cache = DraftCache()
        first_state = self.mtp(self.base, self.runner._tensor(aligned), hidden, cache)[:, -1:]
        first = self.runner._predict(first_state)[0]
        second_state = self.mtp(self.base, self.runner._tensor([first]), first_state, cache)
        borrowed = (self.runner._predict(second_state)[0] + 1) % self.base.config.vocab_size
        third_state = self.mtp(self.base, self.runner._tensor([borrowed]), second_state, cache)
        third = self.runner._predict(third_state)[0]

        def propose(seq, _):
            return [first, borrowed] if len(seq) == len(self.prompt) + 1 else []

        calls = []

        def observe(module, args):
            _, ids, state, cache = args
            calls.append((len(cache), ids[0].tolist(), state.clone()))

        hook = self.mtp.register_forward_pre_hook(observe)
        try:
            result = self.runner.generate(self.prompt, 5, "cascade", propose, depth=3, eos_ids=[])
        finally:
            hook.remove()
        target = self.runner.generate(self.prompt, 5, eos_ids=[])
        self.assertEqual(result["token_ids"], target["token_ids"])
        self.assertEqual(result["target_calls"], target["target_calls"])
        self.assertEqual(result["mtp_calls"], len(calls))
        n = len(self.prompt)
        self.assertEqual(
            [(pos, ids) for pos, ids, _ in calls[:3]],
            [(0, aligned), (n, [first]), (n + 1, [borrowed])],
        )
        torch.testing.assert_close(calls[2][2], second_state)
        self.assertEqual(result["steps"][0]["draft_ids"], [first, borrowed, third])
        self.assertEqual(result["steps"][0]["subdraft_forwarded"], 1)

    def test_accepted_suffix_replaces_mtp_work(self):
        # Artificial perfect draft boundary test. No benchmark uses this.
        with torch.no_grad():
            self.base.embed_tokens.weight.zero_()
        result = self.runner.generate(self.prompt, 12, "cascade", lambda seq, h: [0, 0], eos_ids=[])
        baseline = self.runner.generate(self.prompt, 12, "mtp", eos_ids=[])
        self.assertEqual(result["token_ids"], [0] * 12)
        self.assertLess(result["mtp_calls"], baseline["mtp_calls"])
        self.assertGreater(result["subdraft_accepted"], 0)
        self.assertEqual(result["subdraft_forwarded"], result["subdraft_accepted"])


if __name__ == "__main__":
    unittest.main()
