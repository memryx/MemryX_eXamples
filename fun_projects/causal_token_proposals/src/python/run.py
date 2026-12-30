# SPDX-License-Identifier: MIT
"""Matched Qwen3.5-4B benchmark. Only explicit --backend mx3 opens hardware."""

import argparse
import os
from pathlib import Path
import threading
import time

import psutil
import torch
from transformers import AutoTokenizer

from bench_qwen import benchmark, check_ram
from core import sha, write_json
from frames import Capture, Replay
from mx3 import Accelerator
from proposer import Head, Reference, qualify, read_bundle
from qwen_mtp import QwenRunner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--backend", choices=("cpu", "mx3", "replay"), required=True)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--recording-sha256")
    parser.add_argument("--bridge", type=Path)
    parser.add_argument("--dfp", type=Path)
    parser.add_argument("--dfp-sha256")
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    hardware = args.backend == "mx3"
    opts = (args.bridge, args.dfp, args.dfp_sha256)
    if (hardware and not all(opts)) or (not hardware and any(opts)):
        parser.error("Supply the bridge, DFP and SHA-256 together for MX3 only")
    playback = (args.recording, args.recording_sha256)
    if (args.backend == "replay" and not all(playback)) or (
        args.backend != "replay" and any(playback)
    ):
        parser.error("Supply a recording and its SHA-256 together for replay only")
    if args.capture and (
        args.backend != "cpu"
        or args.capture.exists()
        or args.capture.resolve() == args.report.resolve()
    ):
        parser.error("Use a fresh capture path with the CPU backend only")
    if args.report.exists() or args.report.with_suffix(args.report.suffix + ".tmp").exists():
        raise FileExistsError("Choose a fresh report")
    if (
        not os.environ.get("CUDA_VISIBLE_DEVICES")
        or torch.cuda.device_count() != 1
        or torch.cuda.mem_get_info()[0] < 12 * 1024**3
        or psutil.virtual_memory().available < 14 * 1024**3
    ):
        raise RuntimeError(
            "Select one free GPU with 12 GiB available and 14 GiB available host RAM"
        )
    torch.manual_seed(630)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(
        11.5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0
    )
    card = read_bundle(args.bundle)
    cpu = Reference(args.bundle / "weights.npz")
    stop, samples = threading.Event(), []
    watcher = threading.Thread(target=check_ram, args=(stop, samples), daemon=True)
    watcher.start()
    device = None
    try:
        start = time.perf_counter()
        runner = QwenRunner.from_local(args.model, progress=lambda t: print(t, flush=True))
        tok = AutoTokenizer.from_pretrained(
            args.model, local_files_only=True, trust_remote_code=False
        )
        if tok.eos_token_id != 248046 or any(v >= len(tok) for v in card["shortlist"]):
            raise ValueError("Tokenizer does not match the learned ID table")
        context = dict(
            backend=args.backend,
            load_s=time.perf_counter() - start,
            card_sha256=sha(args.bundle / "model.json"),
            calibration_cpu=qualify(args.bundle, cpu),
        )
        capture = Capture(cpu, card) if args.capture else None
        lanes = {"cpu+mtp": capture or Head(cpu, card)}
        if args.backend == "replay":
            replay = Replay(*playback, card, cpu)
            lanes["replay+mtp"] = replay
        if hardware:
            device = Accelerator(*opts)
            context.update(mx3=device.identity, calibration_mx3=qualify(args.bundle, device))
            context["calibration_ms"] = device.times_ms.copy()
            device.times_ms.clear()
            lanes["mx3+mtp"] = Head(device, card)
        report = benchmark(
            runner,
            tok,
            args.report,
            [0, 4, 8, 12, 16, 20],
            24,
            extra=lanes,
            repeats=args.repeats,
            context=context,
        )
        if args.backend == "replay":
            context["replay"] = replay.finish()
        if capture and report["all_equal"]:
            context["capture"] = capture.finish(args.capture)
        if device:
            expected = sum(r["subdraft_calls"] for r in report["rows"] if r["lane"] == "mx3+mtp")
            if not expected or expected != len(device.times_ms):
                raise RuntimeError("Lost native attribution")
            context["device_ms"] = device.times_ms
            device.close()
            context["closed"] = True
        report.update(
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
            min_available_system_bytes=min(x[0] for x in samples),
        )
        write_json(args.report, report)
        if not report["all_equal"]:
            raise RuntimeError("One or more outputs differ from the target")
        print(report["summary"])
    finally:
        stop.set()
        watcher.join(timeout=2)
        if device:
            device.close()


if __name__ == "__main__":
    main()
