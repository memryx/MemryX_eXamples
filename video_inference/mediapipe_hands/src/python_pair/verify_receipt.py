# Copyright (c) 2026 Forgekeeper Studios.
# SPDX-License-Identifier: MIT
"""Compare an isolated PAIR hand inference response with its native receipt.

No network requests or inference are performed by this offline checker.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

MODEL = "mx3:Handpose_estimation_mediapipe_224_224_3_onnx"
MAX_BYTES = 2 * 1024 * 1024
COUNTS = (1, 1, 63, 63)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value)


def outputs(value):
    require(isinstance(value, list) and len(value) == 4, "output port count")
    result = []
    for port, (row, count) in enumerate(zip(value, COUNTS)):
        require(isinstance(row, dict) and type(row.get("port")) is int
                and row["port"] == port and type(row.get("elements")) is int
                and row["elements"] == count and row.get("finite") is True
                and digest(row.get("sha256")), "output port metadata")
        sample = row.get("sample")
        require(isinstance(sample, list) and len(sample) == min(8, count)
                and all(finite(v) for v in sample), "output sample")
        result.append((port, count, row["sha256"].lower(), sample))
    return result


def compare(response, receipt):
    require(isinstance(response, dict) and isinstance(receipt, dict), "JSON object required")
    require(response.get("model") == MODEL and response.get("task") == "hand_landmarks"
            and response.get("hardware_authority") == "native_mx3_pcie"
            and response.get("cpu_fallback_used") is False
            and response.get("consumer_ready") is True, "PAIR authority or typed model")
    require(receipt.get("provider") == "mx3" and receipt.get("execution") == "mx3-hardware"
            and receipt.get("state") == "completed" and receipt.get("mode") == "SHARED"
            and receipt.get("capability_id") == "mx3.hand_landmarks_roi"
            and receipt.get("fallback_used") is False
            and receipt.get("consumer_ready") is True
            and receipt.get("semantic_accuracy_claimed") is False, "native receipt authority")
    for field in ("job_id", "receipt_id", "worker_pid", "device_id", "dfp_sha256"):
        require(field in response and field in receipt
                and type(response[field]) is type(receipt[field])
                and response[field] == receipt[field], "receipt identity or ownership")
    require(isinstance(response["job_id"], str)
            and re.fullmatch(r"mx3-[0-9a-f]{32}", response["job_id"])
            and response["job_id"] == response["receipt_id"]
            and type(response["worker_pid"]) is int and response["worker_pid"] > 0
            and type(response["device_id"]) is int and response["device_id"] >= 0
            and digest(response["dfp_sha256"]), "invalid receipt identity")
    before, after = (response.get(k) for k in
                     ("completed_requests_before", "completed_requests_after"))
    require(type(before) is int and type(after) is int and 0 <= before < after,
            "native completion counter did not advance")
    latency = response.get("native_latency_ms")
    require(finite(latency) and latency >= 0 and latency == receipt.get("latency_ms"),
            "native latency mismatch")
    require(type(response.get("output_count")) is int
            and type(receipt.get("output_count")) is int
            and response.get("output_count") == receipt.get("output_count") == 128
            and response.get("output_sha256") is None and receipt.get("output_sha256") is None,
            "output count or aggregate digest mismatch")
    require(outputs(response.get("outputs")) == outputs(receipt.get("outputs")),
            "output digest/sample mismatch")
    hand = response.get("hand_roi")
    native_hand = receipt.get("hand_roi")
    require(isinstance(hand, dict) and isinstance(native_hand, dict)
            and hand.get("hand_present") is True and hand.get("cpu_neural_inference") is False
            and hand.get("world_projection_admitted") is False
            and hand.get("full_frame_tracking_admitted") is False,
            "hand ROI consumer scope")
    points = hand.get("landmarks_normalized_roi")
    require(isinstance(points, list) and len(points) == 21
            and all(isinstance(p, list) and len(p) == 3 and all(finite(v) for v in p)
                    for p in points)
            and all(native_hand.get(k) == v for k, v in hand.items()
                    if k != "consumer_scope"), "hand ROI receipt mismatch")
    return {"receipt_contract_match": True, "output_ports": 4,
            "output_values": 128, "landmark_count": 21,
            "reported_cpu_fallback": False, "counter_advanced": True,
            "native_latency_ms": latency, "independent_hardware_attestation": False,
            "full_tensor_hash_recomputed": False, "model_accuracy_validated": False}


def read_json(path):
    with path.open("rb") as file:
        payload = file.read(MAX_BYTES + 1)
    require(len(payload) <= MAX_BYTES, "receipt exceeds size limit")
    return json.loads(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response", type=Path, required=True)
    parser.add_argument("--native-receipt", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = read_json(args.native_receipt)
        if isinstance(receipt, dict) and "receipt" in receipt:
            receipt = receipt["receipt"]
        print(json.dumps(compare(read_json(args.response), receipt), allow_nan=False))
    except (ValueError, OSError, TypeError, OverflowError):
        print("Native receipt comparison failed; no response data printed.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
