"""
cf_codec.decompositions - pluggable series -> components transforms.

Every decomposer maps a 1-D series of length ``L`` to an array of shape
``(n_components, L)`` whose rows sum back to the input exactly (up to float
precision). Row order is stable, so row ``i`` is comparable across series of
the same dataset. Multivariate series are decomposed channel by channel.

==============  =========================================================
name            components
==============  =========================================================
``emd``         intrinsic mode functions (``emd.sift.sift``, IMFACT baseline)
``wavelet``     one multiresolution level per row (PyWavelets DWT)
``fourier``     log-spaced frequency bands, lowest band includes the trend
``stl``         trend / seasonal / residual (falls back to ``fourier``)
``eigen``       leading SSA elementary series + residual
``shapelet``    highest-variance local windows + remainder
``changepoint`` piecewise segments from binary segmentation
``quantile``    rolling-median trend / spikes / noise
==============  =========================================================
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def _single(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(1, -1)


class Decomposer:
    def decompose(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def reconstruct(components: np.ndarray) -> np.ndarray:
        return np.asarray(components).sum(axis=0)


class EMDDecomposer(Decomposer):
    """Empirical Mode Decomposition; the last IMF is the residual trend."""

    def __init__(self, max_imfs: int = 6):
        self.max_imfs = max_imfs

    def decompose(self, x):
        import emd

        try:
            comps = emd.sift.sift(np.asarray(x, dtype=np.float64), max_imfs=self.max_imfs).T
        except Exception:  # constant or too few extrema
            return _single(x)
        return comps.astype(np.float32) if len(comps) else _single(x)


class WaveletDecomposer(Decomposer):
    """Multiresolution analysis of a periodized DWT: one row per level."""

    def __init__(self, wavelet: str = "db4", level: int | None = None):
        self.wavelet = wavelet
        self.level = level

    def decompose(self, x):
        import pywt

        x = np.asarray(x, dtype=np.float64)
        max_level = pywt.dwt_max_level(len(x), pywt.Wavelet(self.wavelet).dec_len)
        level = min(self.level or max_level, max_level)
        if level < 1:
            return _single(x)
        coeffs = pywt.wavedec(x, self.wavelet, level=level, mode="periodization")
        comps = []
        for i in range(len(coeffs)):
            only_i = [c if j == i else np.zeros_like(c) for j, c in enumerate(coeffs)]
            comps.append(pywt.waverec(only_i, self.wavelet, mode="periodization")[: len(x)])
        return np.stack(comps).astype(np.float32)


class FourierDecomposer(Decomposer):
    """Disjoint, log-spaced bands of the real FFT. The bands partition the
    spectrum, so they sum back to ``x`` exactly and no band can exceed the
    signal's own energy."""

    def __init__(self, n_bands: int = 4):
        self.n_bands = n_bands

    def decompose(self, x):
        x = np.asarray(x, dtype=np.float64)
        spec = np.fft.rfft(x)
        n_bins = len(spec)
        edges = np.unique(np.geomspace(1, n_bins, self.n_bands + 1).astype(int))
        edges[0], edges[-1] = 0, n_bins
        bins = np.arange(n_bins)
        comps = [np.fft.irfft(np.where((bins >= a) & (bins < b), spec, 0), n=len(x))
                 for a, b in zip(edges[:-1], edges[1:])]
        return np.stack(comps).astype(np.float32)


def estimate_period(x: np.ndarray, min_period: int = 4, threshold: float = 0.3) -> int | None:
    """First-peak-style ACF period estimate; ``None`` if no lag reaches ``threshold``."""
    xc = np.asarray(x, dtype=np.float64) - np.mean(x)
    denom = float(xc @ xc)
    max_lag = min(len(xc) // 2, 200)
    if denom < 1e-12 or max_lag <= min_period:
        return None
    acf = np.array([xc[:-lag] @ xc[lag:] for lag in range(min_period, max_lag)]) / denom
    peak = int(np.argmax(acf))
    return peak + min_period if acf[peak] >= threshold else None


class STLDecomposer(Decomposer):
    """Trend / seasonal / residual via statsmodels' STL with an ACF-estimated
    period; falls back to :class:`FourierDecomposer` when there is none."""

    def __init__(self, period: int | None = None):
        self.period = period
        self._fallback = FourierDecomposer()

    def decompose(self, x):
        x = np.asarray(x, dtype=np.float64)
        period = self.period or estimate_period(x)
        if not period or 2 * period >= len(x):
            return self._fallback.decompose(x)
        try:
            from statsmodels.tsa.seasonal import STL

            res = STL(x, period=period, robust=True).fit()
        except Exception:
            return self._fallback.decompose(x)
        return np.stack([res.trend, res.seasonal, res.resid]).astype(np.float32)


class EigenDecomposer(Decomposer):
    """Singular Spectrum Analysis: leading elementary reconstructions of the
    trajectory matrix plus the residual."""

    def __init__(self, window: int | None = None, n_components: int = 4):
        self.window = window
        self.n_components = n_components

    def decompose(self, x):
        x = np.asarray(x, dtype=np.float64)
        L = len(x)
        w = min(self.window or max(2, min(L // 4, 40)), L - 1)
        if w < 2:
            return _single(x)
        k = L - w + 1
        traj = sliding_window_view(x, w).T  # (w, k) Hankel matrix
        U, S, Vt = np.linalg.svd(traj, full_matrices=False)
        # Diagonal averaging of a rank-one matrix s * u v^T is a convolution.
        counts = np.convolve(np.ones(w), np.ones(k))
        comps = [S[i] * np.convolve(U[:, i], Vt[i]) / counts for i in range(min(self.n_components, len(S)))]
        comps.append(x - np.sum(comps, axis=0))
        return np.stack(comps).astype(np.float32)


class ShapeletDecomposer(Decomposer):
    """The ``n_shapelets`` highest-variance non-overlapping windows, each kept
    as its own component (zero elsewhere), plus the remainder."""

    def __init__(self, shapelet_length: int | None = None, n_shapelets: int = 3):
        self.shapelet_length = shapelet_length
        self.n_shapelets = n_shapelets

    def decompose(self, x):
        x = np.asarray(x, dtype=np.float64)
        L = len(x)
        w = max(2, self.shapelet_length or max(4, L // 8))
        if w >= L:
            return _single(x)
        chosen: list[int] = []
        for start in np.argsort(sliding_window_view(x, w).var(axis=1))[::-1]:
            if all(abs(int(start) - s) >= w for s in chosen):
                chosen.append(int(start))
                if len(chosen) >= min(self.n_shapelets, L // w):
                    break
        comps, rest = [], x.copy()
        for start in sorted(chosen):
            comp = np.zeros(L)
            comp[start : start + w] = x[start : start + w]
            rest[start : start + w] = 0.0
            comps.append(comp)
        comps.append(rest)
        return np.stack(comps).astype(np.float32)


def binary_segmentation(x: np.ndarray, max_segments: int = 6, min_gain: float = 0.02, min_size: int = 2) -> list[int]:
    """Greedy top-down piecewise-constant segmentation (L2 cost). Splits the
    segment whose best split removes the most squared error, until
    ``max_segments`` or until the gain drops below ``min_gain`` of the total
    error. Returns the sorted boundaries ``[0, ..., L]``. O(L) per split."""
    x = np.asarray(x, dtype=np.float64)
    total = float(((x - x.mean()) ** 2).sum())
    bounds = [0, len(x)]
    while len(bounds) - 1 < max_segments and total > 1e-12:
        best = (0.0, None)
        for a, b in zip(bounds[:-1], bounds[1:]):
            if b - a < 2 * min_size:
                continue
            seg = x[a:b]
            n = np.arange(min_size, b - a - min_size + 1)
            left = np.cumsum(seg)[n - 1]
            gain = left**2 / n + (seg.sum() - left) ** 2 / (b - a - n) - seg.sum() ** 2 / (b - a)
            i = int(np.argmax(gain))
            if gain[i] > best[0]:
                best = (float(gain[i]), a + int(n[i]))
        if best[1] is None or best[0] < min_gain * total:
            break
        bounds = sorted(bounds + [best[1]])
    return bounds


class ChangepointDecomposer(Decomposer):
    """One component per regime from :func:`binary_segmentation`."""

    def __init__(self, max_segments: int = 6, min_gain: float = 0.02):
        self.max_segments = max_segments
        self.min_gain = min_gain

    def decompose(self, x):
        x = np.asarray(x, dtype=np.float64)
        bounds = binary_segmentation(x, self.max_segments, self.min_gain)
        comps = np.zeros((len(bounds) - 1, len(x)))
        for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
            comps[i, a:b] = x[a:b]
        return comps.astype(np.float32)


def _rolling_quantile(x: np.ndarray, window: int, q: float) -> np.ndarray:
    pad = window // 2
    xp = np.pad(x, (pad, window - 1 - pad), mode="edge")
    return np.quantile(sliding_window_view(xp, window), q, axis=-1)


class QuantileDecomposer(Decomposer):
    """Rolling-median trend, spikes outside the rolling ``[low_q, high_q]``
    band of the residual, and the remaining noise."""

    def __init__(self, window: int | None = None, low_q: float = 0.1, high_q: float = 0.9):
        self.window = window
        self.low_q = low_q
        self.high_q = high_q

    def decompose(self, x):
        x = np.asarray(x, dtype=np.float64)
        w = min(self.window or max(3, len(x) // 10), len(x))
        trend = _rolling_quantile(x, w, 0.5)
        resid = x - trend
        spike = (resid < _rolling_quantile(resid, w, self.low_q)) | (resid > _rolling_quantile(resid, w, self.high_q))
        return np.stack([trend, np.where(spike, resid, 0.0), np.where(spike, 0.0, resid)]).astype(np.float32)


DECOMPOSERS: dict[str, type[Decomposer]] = {
    "emd": EMDDecomposer,
    "wavelet": WaveletDecomposer,
    "fourier": FourierDecomposer,
    "stl": STLDecomposer,
    "eigen": EigenDecomposer,
    "shapelet": ShapeletDecomposer,
    "changepoint": ChangepointDecomposer,
    "quantile": QuantileDecomposer,
}


def make_decomposer(name: str, **kwargs) -> Decomposer:
    if name not in DECOMPOSERS:
        raise ValueError(f"Unknown decomposition '{name}'. Available: {sorted(DECOMPOSERS)}")
    return DECOMPOSERS[name](**kwargs)
