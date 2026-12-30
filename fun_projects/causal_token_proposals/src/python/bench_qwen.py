# SPDX-License-Identifier: MIT
"""Offline paired benchmark with the real Qwen3.5 MTP tensors. No downloads."""

from __future__ import annotations

import datetime
import os
from pathlib import Path
import sys

import numpy as np
import psutil

from core import write_json
from features import ngram
from prompts import TEST
from qwen_mtp import digest


def check_ram(stop, samples):
    # Dedicated benchmark process only. Never signal a service or another job.
    while not stop.is_set():
        avail = psutil.virtual_memory().available
        samples.append((avail, psutil.Process().memory_info().rss))
        if avail < 4 * 1024**3:
            print(
                "Stopping benchmark to preserve 4 GiB free host memory",
                file=sys.stderr,
                flush=True,
            )
            os._exit(79)
        stop.wait(0.5)


def prompt_ids(tok, question):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(rendered, add_special_tokens=False)


def summarize(rows):
    results = {}
    for name in sorted({r["lane"] for r in rows}):
        selected = [r for r in rows if r["lane"] == name and r["stage"] == "warm"]
        if not selected:
            continue
        totals = {
            key: sum(r[key] for r in selected)
            for key in (
                "e2e_ms",
                "target_calls",
                "target_decode_rows",
                "verification_blocks",
                "proposed",
                "accepted",
                "mtp_calls",
                "subdraft_calls",
                "subdraft_proposals",
                "subdraft_agreements",
                "subdraft_forwarded",
                "subdraft_accepted",
                "subdraft_ms",
            )
        }
        latencies = [s["ms"] for r in selected for s in r["steps"]]
        nt = sum(len(r["token_ids"]) for r in selected)
        nb, npd = totals["verification_blocks"], totals["proposed"]
        results[name] = {
            "prompts": len(selected),
            "generated": nt,
            "equal": sum(r["equal"] for r in selected),
            "tokens_per_second": nt * 1000 / totals["e2e_ms"],
            "ttft_ms_p50": float(np.median([r["ttft_ms"] for r in selected])),
            "step_ms_p50": float(np.percentile(latencies, 50)) if latencies else None,
            "step_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
            "rejection_rate": 1 - totals["accepted"] / npd if npd else None,
            "accepted_per_verification": totals["accepted"] / nb if nb else None,
            "proposed_per_verification": npd / nb if nb else None,
            **totals,
        }
    return results


def benchmark(
    runner,
    tok,
    out_path,
    indices,
    limit,
    depth=2,
    extra=None,
    repeats=1,
    context=None,
    verifier="stock",
):
    """Add explicit (name -> callable(prefix, hidden)) external proposer lanes."""
    lanes = {
        "target": ("target", None),
        "mtp": ("mtp", None),
        "ngram+mtp": ("cascade", lambda seq, h: ngram(seq)[0]),
    }
    for name, fn in (extra or {}).items():
        if not name or name in lanes or not callable(fn):
            raise ValueError("Each additional lane must have a unique label and callable")
        lanes[name] = ("cascade", fn)
    rows = []
    report = {
        "schema": "qwen-mtp-verification-v2",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "identity": runner.identity,
        "prompt_ids": indices,
        "max_new_tokens": limit,
        "config": {
            "greedy": True,
            "seed": 630,
            "temperature": 0,
            "batch": 1,
            "depth": depth,
            "verifier": verifier,
            "thinking": False,
            "fresh_request_cache": True,
            "lanes_with_hidden": sorted(extra or {}),
            "warmup": "one separate question, first lane target sees process cold start",
            "timing": "prompt IDs to accepted IDs with final sync, excludes model load and text rendering",
            "calls": "one prefill plus stock single-token calls",
            "tail": "only MTP-agreeing continuations replace MTP tail calls, never the target",
        },
        "source_sha256": {
            Path(module.__file__).name: digest(Path(module.__file__))
            for module in (
                sys.modules[name]
                for name in (
                    __name__,
                    "qwen_mtp",
                    "prompts",
                    "core",
                    "features",
                    "__main__",
                    "proposer",
                    "frames",
                    "mx3",
                )
                if name in sys.modules
            )
        },
        "context": context or {},
        "rows": rows,
        "complete": False,
    }
    names = list(lanes)
    workload = [("first", -1, "warmup", "Write a sentence about a winter meadow.", 0)] + [
        ("warm", i, *TEST[i], rep) for rep in range(repeats) for i in indices
    ]
    for j, (stage, i, group, question, rep) in enumerate(workload):
        prefix = prompt_ids(tok, question)
        order = names[j % len(names) :] + names[: j % len(names)]
        block = {}
        for name in order:
            mode, fn = lanes[name]
            result = runner.generate(
                prefix,
                max_new_tokens=limit,
                mode=mode,
                subdraft=fn,
                depth=depth,
                send_hidden=name in (extra or {}),
                eos_ids=[tok.eos_token_id],
                verifier=verifier,
            )
            block[name] = dict(
                result,
                lane=name,
                stage=stage,
                prompt_index=i,
                category=group,
                repeat=rep,
                ordinal=len(rows),
                prompt_ids=prefix,
            )
            rows.append(block[name])
        for name, row in block.items():
            row["equal"] = row["token_ids"] == block["target"]["token_ids"]
            row["first_disagreement_index"] = next(
                (
                    i
                    for i, (x, y) in enumerate(zip(row["token_ids"], block["target"]["token_ids"]))
                    if x != y
                ),
                None,
            )
            row["full_ids"] = prefix + row["token_ids"]
        equivalent = all(r["equal"] for r in block.values())
        print(
            stage,
            i,
            group,
            "equal",
            equivalent,
            "tok/s",
            {name: round(row["tokens_per_second"], 2) for name, row in block.items()},
            flush=True,
        )
        report["summary"] = summarize(rows)
        report["all_equal"] = all(row["equal"] for row in rows)
        write_json(out_path, report)
    report["complete"] = True
    return report
