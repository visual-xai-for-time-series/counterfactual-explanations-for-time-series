"""
cf_codec.matching - align query components with a donor's components.

Decompositions of two series need not produce the same number of components,
nor in a corresponding order. :func:`match` returns, for every query
component, the index of its donor component (``-1`` if none) and a cost.

- ``"index"``: pair ``query[i]`` with ``ref[min(i, n_ref - 1)]``; cost is the L2 distance.
- ``"hungarian"``: optimal one-to-one assignment over a feature distance
  (``cost_fn``, see :data:`COST_FEATURES`); unmatched query components get ``-1``.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _dominant_frequency(c):
    spec = np.abs(np.fft.rfft(c))
    return np.array([np.fft.rfftfreq(len(c))[np.argmax(spec)] if spec.sum() > 1e-12 else 0.0])


def _energy(c):
    return np.array([np.mean(c**2)])


def _spectral_shape(c):
    spec = np.abs(np.fft.rfft(c))
    return spec / spec.sum() if spec.sum() > 1e-12 else spec * 0.0


# "Is this the same kind of signal?" (first three) vs. "how much would the
# swap change the series?" (l2_distance, proximity-aware).
COST_FEATURES = {
    "dominant_frequency": _dominant_frequency,
    "energy": _energy,
    "spectral_similarity": _spectral_shape,
    "l2_distance": lambda c: np.asarray(c, dtype=np.float64),
}

UNMATCHED_COST = 1e6


def match(query: np.ndarray, ref: np.ndarray, method: str = "hungarian", cost_fn: str = "dominant_frequency"):
    """Return ``(ref_index, cost)``, two arrays of length ``len(query)``."""
    n_q, n_r = len(query), len(ref)
    if method == "index":
        idx = np.minimum(np.arange(n_q), n_r - 1)
        return idx, np.linalg.norm(query - ref[idx], axis=1)
    if method != "hungarian":
        raise ValueError(f"Unknown matching '{method}'. Available: ['hungarian', 'index']")

    feat = COST_FEATURES[cost_fn]
    q_feat = np.stack([feat(c) for c in query])
    r_feat = np.stack([feat(c) for c in ref])
    cost = np.linalg.norm(q_feat[:, None, :] - r_feat[None, :, :], axis=-1)
    rows, cols = linear_sum_assignment(cost)
    idx = np.full(n_q, -1)
    costs = np.full(n_q, UNMATCHED_COST)
    idx[rows], costs[rows] = cols, cost[rows, cols]
    return idx, costs
