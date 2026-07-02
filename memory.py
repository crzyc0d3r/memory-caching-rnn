"""Fixed-size recurrent memory, segment-cached variants, and full attention.

All models share the same underlying storage primitive: a linear
("fast-weight") associative memory. Writing a key/value pair adds the
outer product ``v k^T`` to a state matrix ``S``; reading with a query
``q`` returns ``S q``. With a decay factor below 1 the state slowly
overwrites old associations, which mimics the fixed-capacity memory of
a modern gated RNN.

Readout strategies implemented:

* ``final_state``   -- vanilla RNN behaviour: read only the last state.
* ``residual``      -- memory caching, simplest variant: sum all cached
                       segment checkpoints before reading.
* ``grm``           -- gated residual memory: weigh each checkpoint by
                       an input-dependent gate (here, the softmax of the
                       readout magnitude, a training-free stand-in for a
                       learned gate).
* ``attention``     -- full softmax attention over every stored token
                       (the quadratic upper bound).
"""

from __future__ import annotations

import numpy as np


def run_recurrence(keys: np.ndarray, values: np.ndarray, decay: float) -> np.ndarray:
    """Run the fast-weight recurrence over the whole sequence.

    Returns the final state matrix S of shape (d, d).
    """
    d = keys.shape[1]
    state = np.zeros((d, d))
    for k, v in zip(keys, values):
        state = decay * state + np.outer(v, k)
    return state


def run_recurrence_with_cache(
    keys: np.ndarray, values: np.ndarray, decay: float, n_segments: int
) -> list[np.ndarray]:
    """Run the recurrence, snapshotting the state at each segment boundary.

    Returns a list of N cached state matrices (the last one is the final
    state, so ``final_state`` readout is a special case of this cache).
    """
    length, d = keys.shape
    boundaries = np.linspace(0, length, n_segments + 1, dtype=int)[1:]
    state = np.zeros((d, d))
    cache: list[np.ndarray] = []
    next_boundary = 0
    for t, (k, v) in enumerate(zip(keys, values)):
        state = decay * state + np.outer(v, k)
        if t + 1 == boundaries[next_boundary]:
            cache.append(state.copy())
            next_boundary += 1
    return cache


def read_final_state(cache: list[np.ndarray], query: np.ndarray) -> np.ndarray:
    """Vanilla RNN readout: only the final memory state is visible."""
    return cache[-1] @ query


def read_residual(cache: list[np.ndarray], query: np.ndarray) -> np.ndarray:
    """Residual memory: sum every cached checkpoint, then read."""
    return sum(cache) @ query


def read_grm(cache: list[np.ndarray], query: np.ndarray, beta: float = 4.0) -> np.ndarray:
    """Gated residual memory.

    Each checkpoint gets an input-dependent gate. A checkpoint that still
    holds a strong association for ``query`` produces a large-magnitude
    readout, so we gate by the softmax of readout norms. In the paper the
    gates are learned; the norm heuristic keeps this demo training-free.
    """
    reads = np.stack([s @ query for s in cache])          # (N, d)
    scores = beta * np.linalg.norm(reads, axis=1)         # (N,)
    scores = scores - scores.max()
    gates = np.exp(scores)
    gates = gates / gates.sum()
    return gates @ reads


def read_attention(keys: np.ndarray, values: np.ndarray, query: np.ndarray,
                   beta: float = 8.0) -> np.ndarray:
    """Full softmax attention over all L tokens (O(L^2) reference)."""
    scores = beta * (keys @ query)
    scores = scores - scores.max()
    weights = np.exp(scores)
    weights = weights / weights.sum()
    return weights @ values
