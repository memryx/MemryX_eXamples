# SPDX-License-Identifier: MIT
"""Capture local Qwen3.5-4B greedy teacher data and causal hidden rows.

Only the authored TRAIN and CALIBRATE splits are read here. No test examples,
model downloads, chat history or services are used.
The activation matrix is a local training artifact. Keep it private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

import prompts
from bench_qwen import check_ram, prompt_ids
from core import write_json
from qwen_mtp import QwenRunner, digest


def data_rows(tok):
    rows = []
    seen = set()
    for split, count, expected_templates in (("train", 8, 24), ("calibrate", 4, 6)):
        grouped = defaultdict(list)
        for name, text in prompts.examples(split):
            group = name.rsplit("-", 1)[0]
            grouped[group].append((name, text))
        if len(grouped) != expected_templates:
            raise ValueError("Unexpected prompt inventory")
        for group in sorted(grouped):
            selected = 0
            for name, text in grouped[group]:
                prefix = prompt_ids(tok, text)
                if tuple(prefix) in seen:
                    continue
                seen.add(tuple(prefix))
                rows.append((split, name, prefix))
                selected += 1
                if selected == count:
                    break
            if selected != count:
                raise ValueError("Insufficient distinct prompts in template")
    if len(set(tuple(prefix) for _, _, prefix in rows)) != len(rows):
        raise ValueError("Duplicate tokenized prompts")
    return rows


@torch.inference_mode()
def capture_batch(runner, group, eos, limit):
    """Equal-length text prompts avoid any padding or position correction."""
    if not group or len(set(len(row[2]) for row in group)) != 1:
        raise ValueError("Batch prompts must share a length")
    ids = torch.tensor([row[2] for row in group], device=runner.device, dtype=torch.long)
    cache = None
    sampled = []
    states = []
    for _ in range(limit):
        output = runner.target(input_ids=ids, past_key_values=cache, use_cache=True)
        cache = output.past_key_values
        # Capture the normalized target h[i] that selects token t[i+1].
        # This state does not yet encode t[i+1] or t[i+2].
        h = output.last_hidden_state[:, -1, :].contiguous()
        logits = runner.logits(h)
        ids = logits.argmax(-1, keepdim=True)
        states.append(h)
        sampled.append(ids)
    cont = torch.cat(sampled, dim=1).cpu().tolist()
    hidden = torch.stack(states, dim=1).float().cpu().numpy()
    for (split, name, prefix), seq, values in zip(group, cont, hidden, strict=True):
        if eos in seq:
            seq = seq[: seq.index(eos) + 1]
        record = {"example": name, "prefix": prefix, "answer": seq, "split": split}
        yield record, values[: len(seq)].copy()


def group_by_length(rows, max_batch):
    groups = defaultdict(list)
    for row in rows:
        groups[len(row[2])].append(row)
    for n in sorted(groups):
        group = groups[n]
        for off in range(0, len(group), max_batch):
            yield group[off : off + max_batch]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batch", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--limit", type=int, choices=range(4, 49), default=32)
    a = parser.parse_args()
    if torch.cuda.device_count() != 1 or not os.getenv("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Select one idle GPU with CUDA_VISIBLE_DEVICES")
    if a.out.exists() and any(a.out.iterdir()):
        raise FileExistsError("Choose an empty output directory for a fresh capture")
    torch.set_num_threads(2)
    torch.manual_seed(630)
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(
        11.5 * 1024**3 / torch.cuda.get_device_properties(0).total_memory, 0
    )
    stop = threading.Event()
    memory = []
    guard = threading.Thread(target=check_ram, args=(stop, memory), daemon=True)
    guard.start()
    try:
        runner = QwenRunner.from_local(
            a.model, device="cuda:0", progress=lambda x: print(x, flush=True)
        )
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
        # The checkpoint's text-level end-of-text token and the chat
        # tokenizer's message terminator are distinct. Match bench_qwen.
        if (tok.eos_token_id, tok.eos_token, runner.target.config.eos_token_id) != (
            248046,
            "<|im_end|>",
            248044,
        ):
            raise ValueError("Unexpected chat/end-of-text convention")
        rows = data_rows(tok)
        batches = list(group_by_length(rows, a.batch))
        meta = dict(
            target=runner.identity,
            seed=630,
            dtype="native BF16 + FP32 GatedDeltaNet",
            decode="greedy",
            prompt_sha256=digest(Path(prompts.__file__)),
            max_new_tokens=a.limit,
            batch_size=a.batch,
            batch_policy="equal-length, no padding; batch arithmetic may differ from width one",
            batches=len(batches),
            train_prompts=192,
            calibration_prompts=24,
            test_used=False,
            prompt_license="MIT, original instructions",
            data="local original-prompt target continuations only",
            torch=runner.identity["torch"],
            transformers=runner.identity["transformers"],
            device=str(runner.device),
            gpu=runner.identity["device_name"],
            tokenizer_sha256=runner.identity["tokenizer_sha256"],
            eos_token_id=tok.eos_token_id,
            text_end_of_text_id=runner.target.config.eos_token_id,
            source_sha256={
                name: digest(Path(__file__).with_name(name))
                for name in ("qwen_mtp.py", "capture_qwen.py", "bench_qwen.py")
            },
            thinking=False,
            state_width=2560,
            state_alignment="row j was the normalized target hidden producing answer[j]; predict answer[j+1:] with answer[:j+1]",
            selection="first eight distinct per TRAIN template, first four distinct per CALIBRATE template in authored seeded order",
            prefix_sha256=hashlib.sha256(
                json.dumps(rows, separators=(",", ":")).encode()
            ).hexdigest(),
        )
        a.out.mkdir(parents=True, exist_ok=True)
        write_json(a.out / "capture_plan.json", meta)
        t0 = time.perf_counter()
        by_name = {}
        print(
            "Capturing",
            len(rows),
            "prompts in",
            len(batches),
            "equal-length batches",
            flush=True,
        )
        for i, group in enumerate(batches):
            if torch.cuda.mem_get_info()[0] < 3 * 1024**3:
                raise RuntimeError("GPU headroom dropped")
            for record, state in capture_batch(runner, group, tok.eos_token_id, a.limit):
                if not np.isfinite(state).all() or state.shape != (
                    len(record["answer"]),
                    2560,
                ):
                    raise ValueError("Invalid teacher state")
                by_name[record["example"]] = (record, state)
            print(
                i + 1,
                len(by_name),
                "teacher responses",
                round(time.perf_counter() - t0, 2),
                "s",
                flush=True,
            )
        if len(by_name) != len(rows):
            raise RuntimeError("Lost teacher responses")
        records = [by_name[name][0] for _, name, _ in rows]
        hidden = np.concatenate([by_name[name][1] for _, name, _ in rows])
        if sum(len(r["answer"]) for r in records) != len(hidden):
            raise ValueError("Misaligned activation matrix")
        temp = a.out / "states.npy.tmp"
        with temp.open("xb") as stream:
            np.save(stream, hidden, allow_pickle=False)
        temp.rename(a.out / "states.npy")
        meta.update(
            teacher_tokens=len(hidden),
            state_sha256=digest(a.out / "states.npy"),
            capture_seconds=time.perf_counter() - t0,
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            min_available_system_bytes=min(v[0] for v in memory),
            peak_working_set_bytes=max(v[1] for v in memory),
        )
        write_json(a.out / "trace.json", {"metadata": meta, "records": records})
        print("Done", len(records), hidden.shape, meta["state_sha256"], flush=True)
    finally:
        stop.set()
        guard.join(timeout=2)


if __name__ == "__main__":
    main()
