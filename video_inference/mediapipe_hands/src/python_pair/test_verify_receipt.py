# Copyright (c) 2026 Forgekeeper Studios.
# SPDX-License-Identifier: MIT
"""Contract fixtures only: these do not represent accelerator execution."""
import copy
import unittest
from verify_receipt import compare, MODEL


def fixture():
    points = [[0.1, 0.2, 0.3] for _ in range(21)]
    hand = {"hand_present": True, "cpu_neural_inference": False,
            "full_frame_tracking_admitted": False, "world_projection_admitted": False,
            "landmarks_normalized_roi": points}
    common = {"job_id": "mx3-" + "a"*32, "receipt_id": "mx3-" + "a"*32,
              "worker_pid": 1, "device_id": 0, "dfp_sha256": "b"*64,
              "output_count": 128, "output_sha256": None, "consumer_ready": True,
              "hand_roi": hand, "outputs": [
                  {"port": i, "elements": n, "finite": True,
                   "sha256": str(i)*64, "sample": [0.0]*min(n,8)}
                  for i,n in enumerate((1,1,63,63))]}
    response = dict(common, model=MODEL, task="hand_landmarks",
                    hardware_authority="native_mx3_pcie", cpu_fallback_used=False,
                    completed_requests_before=1, completed_requests_after=2,
                    native_latency_ms=10.0)
    receipt = dict(common, provider="mx3", execution="mx3-hardware", mode="SHARED",
                   state="completed", capability_id="mx3.hand_landmarks_roi",
                   fallback_used=False, semantic_accuracy_claimed=False, latency_ms=10.0)
    return copy.deepcopy(response), copy.deepcopy(receipt)


class TestReceipt(unittest.TestCase):
    def test_match(self):
        self.assertTrue(compare(*fixture())["receipt_contract_match"])

    def test_reject_mismatch(self):
        mutations = [
            (0, "cpu_fallback_used", True), (1, "fallback_used", True),
            (1, "state", "failed"), (0, "completed_requests_after", 1),
            (1, "worker_pid", 2), (1, "dfp_sha256", "c"*64),
            (0, "output_count", 127), (1, "latency_ms", 11.0),
            (0, "consumer_ready", False), (0, "native_latency_ms", float("nan")),
        ]
        for idx, field, value in mutations:
            with self.subTest(field=field):
                pair = fixture()
                pair[idx][field] = value
                with self.assertRaises(ValueError):
                    compare(*pair)

    def test_reject_digest_and_scope(self):
        for field, value in (("sha256", "f"*64), ("finite", False), ("elements", 62)):
            pair = fixture()
            pair[1]["outputs"][2][field] = value
            with self.assertRaises(ValueError):
                compare(*pair)
        pair = fixture()
        pair[0]["hand_roi"]["full_frame_tracking_admitted"] = True
        with self.assertRaises(ValueError):
            compare(*pair)

    def test_reject_missing_identity(self):
        pair = fixture()
        del pair[1]["receipt_id"]
        with self.assertRaises(ValueError):
            compare(*pair)


if __name__ == "__main__":
    unittest.main()
