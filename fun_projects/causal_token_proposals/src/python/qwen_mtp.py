# SPDX-License-Identifier: MIT
"""Offline greedy text verifier for Qwen3.5-4B's own BF16 MTP layer.

This adapter is pinned to the APIs in transformers 5.4.0. No remote model code.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from transformers import __version__ as transformers_version
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextModel,
    Qwen3_5TextRotaryEmbedding,
)

Subdraft = Callable[[list[int], np.ndarray | None], list[int]]
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
FILES = {
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _expected_dtype(key: str):
    # Preserve the higher precision of the 48 serialized GatedDeltaNet tensors.
    if key.endswith((".linear_attn.A_log", ".linear_attn.norm.weight")):
        return torch.float32
    return torch.bfloat16


def _mask(length: int, offset: int, reference: torch.Tensor) -> torch.Tensor | None:
    """Right-aligned causal mask for a query block following offset cached rows."""
    if length == 1:
        return None
    return reference.new_full((1, 1, length, offset + length), -torch.inf).triu(offset + 1)


class DraftCache:
    """Single full-attention layer. Extended speculative keys are always trimmed."""

    def __init__(self):
        self.k = self.v = None

    def __len__(self):
        return 0 if self.k is None else self.k.size(2)

    def update(self, key, value, layer_idx):
        if layer_idx != 0:
            raise ValueError("Only the common one-layer MTP checkpoint is supported")
        self.k = key if self.k is None else torch.cat((self.k, key), dim=2)
        self.v = value if self.v is None else torch.cat((self.v, value), dim=2)
        return self.k, self.v

    def crop(self, n):
        if not 0 < n <= len(self):
            raise ValueError("Invalid draft cache length")
        self.k, self.v = self.k[:, :, :n], self.v[:, :, :n]


class EmbeddedMTP(nn.Module):
    """Exact dense Qwen3.5 single full-attention head, with the original key names."""

    def __init__(self, config):
        super().__init__()
        d = config.hidden_size
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(d, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(d, eps=config.rms_norm_eps)
        self.fc = nn.Linear(d * 2, d, bias=False)
        full = copy.deepcopy(config)
        full.layer_types, full.num_hidden_layers = ["full_attention"], 1
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(full, 0)])
        self.norm = Qwen3_5RMSNorm(d, eps=config.rms_norm_eps)

    def forward(self, base, ids, hidden, cache):
        # Pair t[i+1] with target h[i]. h[i] predicted t[i+1].
        if ids.shape != hidden.shape[:2] or ids.shape[0] != 1:
            raise ValueError("MTP requires one aligned sequence")
        embedded = self.pre_fc_norm_embedding(base.embed_tokens(ids))
        x = self.fc(torch.cat((embedded, self.pre_fc_norm_hidden(hidden)), dim=-1))
        n, offset = ids.size(1), len(cache)
        pos = torch.arange(offset, offset + n, device=x.device).unsqueeze(0)
        out = self.layers[0](
            x,
            position_embeddings=base.rotary_emb(x, pos),
            position_ids=pos,
            attention_mask=_mask(n, offset, x),
            past_key_values=cache,
        )
        return self.norm(out)


def _ids(seq, vocab: int, max_len: int, *, empty_ok=False):
    if not isinstance(seq, (list, tuple)) or not (int(not empty_ok) <= len(seq) <= max_len):
        raise ValueError("Invalid token count")
    if any(type(t) is not int or not 0 <= t < vocab for t in seq):
        raise ValueError("IDs must be in this checkpoint's vocabulary")
    return list(seq)


class QwenRunner:
    """One-request text-only greedy runner. Every generate owns fresh caches."""

    def __init__(self, target, mtp, *, identity=None):
        self.target = target.eval()
        self.mtp = mtp.eval()
        self.identity = identity or {}
        self.device = self.target.embed_tokens.weight.device
        self.vocab_size = self.target.config.vocab_size

    @classmethod
    def from_local(cls, model_path, *, device="cuda:0", dtype=torch.bfloat16, progress=None):
        """Load only the text trunk and native head from indexed safetensors."""
        if transformers_version != "5.4.0":
            raise RuntimeError("Use the verified transformers 5.4.0 API")
        p = Path(model_path)
        index = p / "model.safetensors.index.json"
        starts = time.perf_counter()
        for filename, expected_hash in FILES.items():
            if not filename.endswith(".safetensors") and digest(p / filename) != expected_hash:
                raise ValueError(f"Unexpected checkpoint file {filename}")
        cfg = json.loads((p / "config.json").read_text(encoding="utf-8"))
        c = cfg["text_config"]
        if (
            cfg["model_type"],
            c["model_type"],
            c.get("mtp_num_hidden_layers"),
            c.get("mtp_use_dedicated_embeddings"),
            c.get("tie_word_embeddings"),
            c["hidden_size"],
            c["vocab_size"],
            c["num_hidden_layers"],
        ) != ("qwen3_5", "qwen3_5_text", 1, False, True, 2560, 248320, 32):
            raise ValueError(
                "Supported checkpoint is the dense, tied Qwen3.5-4B with one MTP layer"
            )
        if dtype != torch.bfloat16:
            raise ValueError("BF16 checkpoint required for the matched native-head comparison")
        d = torch.device(device)
        if d.type == "cuda":
            if torch.cuda.mem_get_info(d)[0] < 11 * 1024**3:
                raise RuntimeError("Insufficient GPU headroom for a dedicated 4B test")
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("Selected GPU lacks BF16 support")
        config = Qwen3_5TextConfig.from_dict(c)
        config._attn_implementation = "eager"
        with torch.device("meta"):
            trunk = Qwen3_5TextModel(config)
            mtp = EmbeddedMTP(config)
        wm = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        prefixes = ("model.language_model.", "mtp.")
        modules = (trunk, mtp)
        expected = {
            prefix + k: v
            for module, prefix in zip(modules, prefixes)
            for k, v in module.state_dict().items()
        }
        indexed = {k for k in wm if k.startswith(prefixes)}
        if expected.keys() != indexed:
            raise ValueError(f"Tensor inventory mismatch {sorted(indexed ^ expected.keys())[:5]}")
        by_shard = {}
        for k in expected:
            shard = wm[k]
            if Path(shard).name != shard or not shard.endswith(".safetensors"):
                raise ValueError("Bad safetensors shard path")
            by_shard.setdefault(shard, []).append(k)
        state, hashes, sizes = {}, {}, {}
        for shard in sorted(by_shard):
            path = p / shard
            sizes[shard] = path.stat().st_size
            if progress:
                progress(f"Verifying {shard}")
            hashes[shard] = digest(path)
            if hashes[shard] != FILES[shard]:
                raise ValueError("Local checkpoint blob digest mismatch")
            with safe_open(str(path), framework="pt", device="cpu") as data:
                for ix, k in enumerate(by_shard[shard]):
                    if progress and ix % 50 == 0:
                        progress(f"Loading {shard} row {ix}: {k}")
                    t = data.get_tensor(k)
                    if t.shape != expected[k].shape or t.dtype != _expected_dtype(k):
                        raise ValueError(f"Checkpoint shape or type mismatch {k}")
                    # Keep each staged host allocation bounded. In particular, avoid
                    # one giant GPU DMA from a memory-mapped embedding file on Windows.
                    if d.type == "cuda":
                        dest = torch.empty_like(t, device=d)
                        rows = max(1, (32 << 20) // (t.element_size() * t[0].numel()))
                        for dst, src in zip(dest.split(rows), t.split(rows)):
                            dst.copy_(src.clone())
                        state[k] = dest
                    else:
                        state[k] = t.to(d)
        if progress:
            progress("Attaching verified native parameters")
        for module, prefix in zip(modules, prefixes):
            subset = {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}
            module.load_state_dict(subset, assign=True, strict=True)
        # Rotary buffers are not serialized and must not remain meta tensors.
        trunk.rotary_emb = Qwen3_5TextRotaryEmbedding(config, device=d)
        for module in modules:
            if any(t.is_meta for t in (*module.buffers(), *module.parameters())):
                raise RuntimeError("Uninitialized model tensor")
        identity = {
            "model": "Qwen/Qwen3.5-4B",
            "revision": REVISION,
            "license": "Apache-2.0",
            "dtype": "native BF16 + 48 FP32 GatedDeltaNet tensors",
            "vocab_size": c["vocab_size"],
            "files": FILES,
            "tokenizer_sha256": digest(p / "tokenizer.json"),
            "config_sha256": digest(p / "config.json"),
            "index_sha256": digest(index),
            "shard_sha256": hashes,
            "shard_bytes": sizes,
            "torch": str(torch.__version__),
            "transformers": transformers_version,
            "mtp_tensors": len(mtp.state_dict()),
            "mtp_parameters": sum(t.numel() for t in mtp.parameters()),
            "text_tensors": len(trunk.state_dict()),
            "load_and_integrity_s": time.perf_counter() - starts,
            "device": str(d),
            "device_name": torch.cuda.get_device_name(d) if d.type == "cuda" else "cpu",
            "attention": "eager",
            "shared_output_head": True,
        }
        return cls(trunk, mtp, identity=identity)

    def logits(self, h):
        return F.linear(h, self.target.embed_tokens.weight)

    def _predict(self, h):
        return self.logits(h).argmax(dim=-1)[0].tolist()

    def _tensor(self, ids):
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int,
        mode: str = "target",
        subdraft: Subdraft | None = None,
        *,
        depth: int = 2,
        send_hidden: bool = True,
        eos_ids: Sequence[int] | None = None,
        verifier: str = "stock",
    ):
        """Generate up to a fixed limit, preserving authoritative target argmax.

        target uses stock Transformers prefill + cached one-token decode.
        mtp generates a recursive native draft of depth 1..3.
        cascade substitutes only echoed suffixes when the first candidate
        matches the native MTP argmax. All suffixes need target verification.
        subdraft verifies the callback directly, without a native-head gate.
        Stock verification executes one target call per token, including accepted
        draft tokens. Every committed ID is chosen by the ordinary one-token verifier.
        """
        if verifier != "stock":
            raise ValueError("Only stock verification is supported")
        if mode not in {"target", "mtp", "cascade", "subdraft"}:
            raise ValueError("Unknown mode")
        if (mode in {"cascade", "subdraft"}) != (subdraft is not None):
            raise ValueError("Subdraft callback required only for cascade and subdraft")
        if type(depth) is not int or not 1 <= depth <= 3 or (mode == "cascade" and depth < 2):
            raise ValueError("Use depth 1..3 and at least 2 for a cascade")
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 512:
            raise ValueError("Use a bounded generation limit in [1, 512]")
        prefix = _ids(
            prompt_ids,
            self.vocab_size,
            min(self.target.config.max_position_embeddings, 2048),
        )
        if len(prefix) + max_new_tokens > self.target.config.max_position_embeddings:
            raise ValueError("This request exceeds positional capacity")
        if eos_ids is None:
            eos_ids = self.target.config.eos_token_id
            if type(eos_ids) is int:
                eos_ids = [eos_ids]
        eos = set(_ids(eos_ids or [], self.vocab_size, 16, empty_ok=True))
        n_prompt = len(prefix)
        counts = Counter()
        steps = []
        callback_ms = 0.0
        generated = []
        use_mtp = mode in {"mtp", "cascade"}
        cache = DraftCache()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        result = self.target(input_ids=self._tensor(prefix), use_cache=True)
        counts["target_calls"] = 1
        tc = result.past_key_values
        hidden = result.last_hidden_state
        bonus = self._predict(hidden[:, -1:])[0]
        prefix.append(bonus)
        generated.append(bonus)
        ttft = time.perf_counter() - start
        while len(generated) < max_new_tokens and prefix[-1] not in eos:
            begin = time.perf_counter()
            # The target consumed all confirmed tokens except the latest bonus.
            if tc.get_seq_length() != len(prefix) - 1:
                raise RuntimeError("Target cache position drift")
            budget = min(depth, max_new_tokens - len(generated) - 1)
            draft, sub, sub_raw = [], [], []
            borrowed = 0
            if subdraft is not None and budget > 0 and (mode != "cascade" or budget >= 2):
                before = time.perf_counter()
                h = hidden[0, -1].float().cpu().numpy().copy() if send_hidden else None
                sub_raw = _ids(subdraft(prefix.copy(), h), self.vocab_size, 3, empty_ok=True)
                sub = sub_raw[:budget]
                callback_ms += (time.perf_counter() - before) * 1000
                counts["subdraft_calls"] += 1
                counts["subdraft_proposals"] += len(sub)
            if use_mtp and budget:
                # Append only true target states, never speculative hidden states,
                # to the persistent draft cache.
                if len(cache) + hidden.size(1) != tc.get_seq_length():
                    raise RuntimeError("MTP position mismatch")
                aligned = self._tensor(prefix[len(cache) + 1 :])
                dh = self.mtp(self.target, aligned, hidden, cache)[:, -1:]
                draft = self._predict(dh)
                counts["mtp_calls"] += 1
                mark = len(cache)
                if sub and sub[0] == draft[0]:
                    counts["subdraft_agreements"] += 1
                    if len(sub) > 1 and draft[0] not in eos:
                        for t in sub[1:]:
                            draft.append(t)
                            borrowed += 1
                            if t in eos:
                                break
                if borrowed and len(draft) < budget and draft[-1] not in eos:
                    # The cache still ends at the confirmed prefix. Advance through
                    # each skipped input before the loop consumes the last borrowed ID.
                    for token in draft[:-1]:
                        dh = self.mtp(self.target, self._tensor([token]), dh, cache)
                        counts["mtp_calls"] += 1
                while len(draft) < budget and draft[-1] not in eos:
                    dh = self.mtp(self.target, self._tensor(draft[-1:]), dh, cache)
                    draft.extend(self._predict(dh))
                    counts["mtp_calls"] += 1
                cache.crop(mark)
            elif mode == "subdraft":
                for t in sub:
                    draft.append(t)
                    borrowed += 1
                    if t in eos:
                        break
            # Use precisely the same sequence length, dtype, kernels, cache
            # and token-selection rule as the one-token target reference.
            # Never advance the recurrent cache past a rejected candidate.
            states, chosen, accepted = [], [], 0
            for j, token in enumerate([prefix[-1], *draft]):
                output = self.target(
                    input_ids=self._tensor([token]),
                    past_key_values=tc,
                    use_cache=True,
                )
                tc = output.past_key_values
                states.append(output.last_hidden_state)
                actual = self._predict(output.last_hidden_state)[0]
                chosen.append(actual)
                if j == len(draft) or actual != draft[j]:
                    break
                accepted += 1
                if actual in eos:
                    break
            hidden = states[0] if len(states) == 1 else torch.cat(states, dim=1)
            calls = rows = len(chosen)
            counts["verification_blocks"] += int(bool(draft))
            counts["target_calls"] += calls
            counts["target_decode_rows"] += rows
            counts["proposed"] += len(draft)
            counts["accepted"] += accepted
            counts["subdraft_forwarded"] += borrowed
            offset = 1 if use_mtp else 0
            counts["subdraft_accepted"] += min(borrowed, max(0, accepted - offset))
            generated.extend(chosen)
            prefix.extend(chosen)
            steps.append(
                {
                    "proposed": len(draft),
                    "accepted": accepted,
                    "subdraft_forwarded": borrowed,
                    "target_calls": calls,
                    "prefix_length": len(prefix) - len(chosen),
                    "subdraft_ids": sub_raw,
                    "subdraft_called": bool(
                        subdraft is not None and budget > 0 and (mode != "cascade" or budget >= 2)
                    ),
                    "draft_ids": draft,
                    "confirmed_ids": chosen,
                    "ms": 1000 * (time.perf_counter() - begin),
                }
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = time.perf_counter() - start
        n_accept = counts["accepted"]
        n_propose = counts["proposed"]
        n_blocks = counts["verification_blocks"]
        latencies = [step["ms"] for step in steps]
        metrics = {
            k: counts[k]
            for k in (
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
            )
        }
        return {
            "mode": mode,
            "verifier": "stock" if mode == "target" else verifier,
            "depth": depth,
            "prompt_tokens": n_prompt,
            "token_ids": generated,
            "ttft_ms": ttft * 1000,
            "e2e_ms": seconds * 1000,
            "tokens_per_second": len(generated) / seconds,
            "subdraft_ms": callback_ms,
            **metrics,
            "acceptance_rate": n_accept / n_propose if n_propose else None,
            "rejection_rate": 1 - n_accept / n_propose if n_propose else None,
            "proposed_per_verification": n_propose / n_blocks if n_blocks else None,
            "accepted_per_verification": n_accept / n_blocks if n_blocks else None,
            "step_p50_ms": float(np.percentile(latencies, 50)) if latencies else None,
            "step_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "steps": steps,
        }
