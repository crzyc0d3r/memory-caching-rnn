"""Synthetic key-value recall task and evaluation loop.

A trial presents L random (key, value) pairs, then queries one key drawn
uniformly from the sequence. A model retrieves a vector; the prediction
is the stored value closest (by cosine similarity) to that vector, and
the trial counts as correct when the predicted value belongs to the
queried pair. Because keys and values are random unit vectors, the only
way to succeed is to actually remember the association.
"""

from __future__ import annotations

import numpy as np

from memory import (
    read_attention,
    read_final_state,
    read_grm,
    read_residual,
    run_recurrence_with_cache,
)


def make_trial(rng: np.random.Generator, length: int, dim: int):
    """Sample L unit-norm keys and values plus a query index."""
    keys = rng.normal(size=(length, dim))
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    values = rng.normal(size=(length, dim))
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    query_idx = rng.integers(length)
    return keys, values, query_idx


def decode(retrieved: np.ndarray, values: np.ndarray) -> int:
    """Nearest stored value by cosine similarity."""
    sims = values @ retrieved
    return int(np.argmax(sims))


def evaluate(
    length: int,
    dim: int = 64,
    n_segments: int = 8,
    decay: float = 0.98,
    trials: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Return recall accuracy for each readout strategy at one length."""
    rng = np.random.default_rng(seed)
    hits = {"final_state": 0, "residual": 0, "grm": 0, "attention": 0}

    for _ in range(trials):
        keys, values, qi = make_trial(rng, length, dim)
        query = keys[qi]
        cache = run_recurrence_with_cache(keys, values, decay, n_segments)

        outputs = {
            "final_state": read_final_state(cache, query),
            "residual": read_residual(cache, query),
            "grm": read_grm(cache, query),
            "attention": read_attention(keys, values, query),
        }
        for name, out in outputs.items():
            if decode(out, values) == qi:
                hits[name] += 1

    return {name: h / trials for name, h in hits.items()}


def readout_cost(length: int, dim: int, n_segments: int) -> dict[str, int]:
    """Rough per-query multiply counts, to make the O() story concrete."""
    return {
        "final_state": dim * dim,                 # one S @ q       -> O(1) in L
        "residual": n_segments * dim * dim,       # N cached reads  -> O(N)
        "grm": n_segments * dim * dim,            # N gated reads   -> O(N)
        "attention": 2 * length * dim,            # scores + mix    -> O(L)
    }
