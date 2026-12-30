# SPDX-License-Identifier: MIT
"""Causal adapters: no model sees the verifier's future tokens or modifies its logits."""

import functools

import numpy as np

from core import WIDTH, HEADS, CLASSES

COPY, OTHER = 254, 255


# Fixed, public random features. Distinct prefix positions occupy distinct blocks.
@functools.lru_cache(maxsize=8192)
def code(token):
    # A bounded deterministic ID encoding, independent of Python hash randomization.
    if not 0 <= token < 2**31:
        raise ValueError("invalid token id")
    # Use a digest only to assign the same sign vector on every host.
    import hashlib

    packed = hashlib.sha256(token.to_bytes(4, "little")).digest()[:8]
    return np.unpackbits(np.frombuffer(packed, np.uint8)).astype(np.float32) * 2 - 1


def ngram(prefix, count=HEADS, max_order=8):
    """Longest suffix first, most recent match next. No future tokens in the match."""
    for n in range(min(max_order, len(prefix) - 1), 0, -1):
        suffix = prefix[-n:]
        for i in range(len(prefix) - n - 1, -1, -1):
            if prefix[i : i + n] == suffix:
                return list(prefix[i + n : i + n + count]), n
    return [], 0


@functools.lru_cache(maxsize=1)
def qwen_fold():
    """Signed folding, fixed across all Qwen teacher/generation rows."""
    rng = np.random.RandomState(655)
    return rng.permutation(2560), rng.choice([-1, 1], 2560).astype(np.float32)


def features(prefix, hidden):
    if not prefix:
        raise ValueError("empty prefix")
    x = np.zeros(WIDTH, np.float32)
    state = np.asarray(hidden, dtype=np.float32)
    if state.shape != (2560,) or not np.isfinite(state).all():
        raise ValueError("hidden head requires the aligned verifier state")
    order, sign = qwen_fold()
    state = np.pad(state[order] * sign, (0, 320)).reshape(5, 576).sum(axis=0)
    # Preserve the 1.26 training recipe across NumPy scalar-promotion
    # changes. The epsilon and square root use binary64, then the ratio
    # uses the explicitly rounded binary32 denominator on both hosts.
    scale = np.float32(np.sqrt(float(np.mean(state**2)) + 1e-6))
    x[:576] = np.clip(state / scale, -4, 4)
    ids = prefix[-3:]
    x[-64 * len(ids) :] = np.concatenate([code(int(t)) for t in ids])
    return x


def probabilities(scores):
    a = np.asarray(scores, dtype=np.float32).reshape(HEADS, CLASSES)
    if not np.isfinite(a).all():
        raise ValueError("nonfinite draft scores")
    p = np.exp(a - a.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def predict_ids(scores, shortlist, copies=(), threshold=0.0):
    p = probabilities(scores)
    result = []
    for i, idx in enumerate(p.argmax(-1)):
        if p[i, idx] < threshold or idx == OTHER:
            break
        if idx == COPY:
            if i >= len(copies):
                break
            result.append(int(copies[i]))
        elif idx >= len(shortlist):
            break
        else:
            result.append(int(shortlist[idx]))
    return result
