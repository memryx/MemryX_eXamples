# SPDX-License-Identifier: MIT
"""Train from local teacher traces. No external corpus, downloads or private prompts."""

import argparse
import collections
import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import torch
from torch import nn

from core import CLASSES, HEADS, WIDTH, PROFILE, sha, validate_target, write_json
from features import COPY, OTHER, features, ngram


def prepare(root):
    trace = json.loads((root / "trace.json").read_text())
    cfg = trace["metadata"]
    if cfg["test_used"] or sha(root / "states.npy") != cfg["state_sha256"]:
        raise ValueError("invalid teacher trace")
    validate_target(cfg["target"])
    states = np.load(root / "states.npy", allow_pickle=False, mmap_mode="r")
    rows = trace["records"]
    counts = collections.Counter(
        t for row in rows if row["split"] == "train" for t in row["answer"]
    )
    shortlist = [k for k, _ in counts.most_common(COPY)]
    lookup = {k: i for i, k in enumerate(shortlist)}
    buckets = {s: [[], []] for s in ("train", "calibrate")}
    cursor = 0
    for row in rows:
        x, y = buckets[row["split"]]
        ids, seq = row["prefix"].copy(), row["answer"]
        for j, now in enumerate(seq[:-1]):
            ids.append(now)
            copy, _ = ngram(ids)
            labels = [-100] * HEADS
            for h, future in enumerate(seq[j + 1 : j + HEADS + 1]):
                labels[h] = lookup.get(
                    future, COPY if h < len(copy) and copy[h] == future else OTHER
                )
            x.append(features(ids, states[cursor + j]))
            y.append(labels)
        cursor += len(seq)
    if len(shortlist) != COPY or cursor != len(states):
        raise ValueError("state count mismatch")

    def pack(pair):
        op = np.stack
        return torch.from_numpy(op(pair[0])).float(), torch.from_numpy(op(pair[1])).long()

    return cfg, shortlist, pack(buckets["train"]), pack(buckets["calibrate"])


def export(model, root, x):
    init, nodes, arrays = [], [], {}
    last = "context_features"
    for j, layer in enumerate([model[0], model[3], model[5]]):
        w, b = f"W{j}", f"b{j}"
        output = "future_scores" if j == 2 else f"bias{j}"
        for name, v in (
            (w, layer.weight.detach().numpy().T.copy()),
            (b, layer.bias.detach().numpy()),
        ):
            init.append(numpy_helper.from_array(v, name))
            arrays[name] = v
        nodes += [
            helper.make_node("MatMul", [last, w], [f"mm{j}"], name=f"mm{j}"),
            helper.make_node("Add", [f"mm{j}", b], [output], name=f"add{j}"),
        ]
        if j < 2:
            last = f"relu{j}"
            nodes.append(helper.make_node("Relu", [output], [last], name=last))

    def info(s):
        return helper.make_tensor_value_info(s, TensorProto.FLOAT, [1, WIDTH])

    graph = helper.make_graph(
        nodes, "causal_subdraft", [info("context_features")], [info("future_scores")], init
    )
    artifact = helper.make_model(
        graph,
        producer_name="Forgekeeper Studios",
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(artifact, full_check=True)
    path = root / "proposer.onnx"
    onnx.save(artifact, path)
    np.savez(root / "weights.npz", **arrays)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    with torch.inference_mode():
        expected = model(x).numpy()
    found = np.vstack([session.run(None, {"context_features": v[None]})[0] for v in x.numpy()])
    np.testing.assert_allclose(found, expected, atol=2e-4, rtol=2e-5)
    np.save(root / "probe_inputs.npy", x.numpy(), allow_pickle=False)
    np.save(root / "probe_reference.npy", found, allow_pickle=False)
    return float(np.max(np.abs(found - expected)))


def metrics(scores, y):
    scores = scores.view(-1, HEADS, CLASSES)
    valid = y != -100
    order = scores.topk(5, -1).indices
    right = (order == y.unsqueeze(-1)) & valid.unsqueeze(-1) & (y.unsqueeze(-1) != -100)
    # Per-head classification accuracy includes OTHER. Accepted prefixes are measured separately.
    return {
        "top1": (right[:, :, 0].sum(0) / valid.sum(0)).tolist(),
        "top5": (right.any(-1).sum(0) / valid.sum(0)).tolist(),
        "distinct_top1": int(torch.unique(order[:, 0, 0]).numel()),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    t0 = time.monotonic()
    torch.set_num_threads(a.threads)
    torch.manual_seed(723)
    root = a.directory
    root.mkdir(exist_ok=False, parents=True)
    cfg, shortlist, (x, y), (vx, vy) = prepare(a.trace)
    print("hidden", x.shape, vx.shape, flush=True)
    net = nn.Sequential(
        nn.Linear(WIDTH, 256),
        nn.ReLU(),
        nn.Dropout(0.12),
        nn.Linear(256, 192),
        nn.ReLU(),
        nn.Linear(192, HEADS * CLASSES),
    )
    optim = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.02)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    best, history = float("inf"), []
    for epoch in range(a.epochs):
        net.train()
        for indices in torch.randperm(len(x)).split(256):
            optim.zero_grad(set_to_none=True)
            loss = loss_fn(net(x[indices]).reshape(-1, CLASSES), y[indices].flatten())
            loss.backward()
            optim.step()
        net.eval()
        with torch.inference_mode():
            scores = net(vx)
            val = loss_fn(scores.reshape(-1, CLASSES), vy.flatten()).item()
            history.append(round(val, 6))
            if val < best:
                best, best_epoch = val, epoch + 1
                selected = {k: w.clone() for k, w in net.state_dict().items()}
        print(epoch + 1, "calibration cross entropy", history[-1], flush=True)
        if epoch + 1 - best_epoch >= 4:
            break
    net.load_state_dict(selected)
    net.eval()
    with torch.inference_mode():
        scores = net(vx)
        perf = metrics(scores, vy)
    if perf["distinct_top1"] < 4:
        raise RuntimeError("collapsed ranking")
    err = export(net, root, vx[torch.linspace(0, len(vx) - 1, 64).long()])
    card = dict(
        schema=1,
        mode="hidden",
        profile=PROFILE,
        train_examples=len(x),
        calibration_examples=len(vx),
        target=cfg["target"],
        seed=723,
        tokenizer_sha256=validate_target(cfg["target"])[0],
        state_width=validate_target(cfg["target"])[1],
        shortlist=shortlist,
        input={"name": "context_features", "shape": [1, WIDTH], "dtype": "float32"},
        output={"name": "future_scores", "shape": [1, WIDTH], "dtype": "float32"},
        layout="horizon-major, three groups of 256",
        adapter="causal_v1",
        alignment="h[j] predicts committed token j, labels start at j+1",
        trace_sha256=sha(a.trace / "trace.json"),
        loss=history,
        selected_epoch=best_epoch,
        calibration=perf,
        onnx_reference_max_abs=err,
        torch=torch.__version__,
        params=sum(v.numel() for v in net.parameters()),
        hashes={
            f: sha(root / f)
            for f in ("weights.npz", "proposer.onnx", "probe_inputs.npy", "probe_reference.npy")
        },
        seconds=time.monotonic() - t0,
    )
    write_json(root / "model.json", card)
    print(perf, "export max abs", err, "seconds", card["seconds"])


if __name__ == "__main__":
    main()
