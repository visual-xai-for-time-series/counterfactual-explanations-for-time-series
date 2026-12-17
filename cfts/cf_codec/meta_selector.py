"""Dataset-level meta-classifier recommending a CoDec decomposition (and search
strategy) from unsupervised time-series characteristics.

Fitted on CoDec's cross-dataset evaluation logs (``experiments/results/``)
using row-centered relative win rates (or utilities) across decomposers so the
selector predicts which decomposer beats the others for a given dataset's signal
regime, rather than modeling absolute classifier accuracy.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from cfts.cf_codec.decompositions import (
    ChangepointDecomposer,
    EigenDecomposer,
    ShapeletDecomposer,
    estimate_period,
)

DECOMPOSITIONS = ("emd", "wavelet", "fourier", "stl", "eigen", "shapelet", "changepoint", "quantile")
CORE_FEATURES = ("log_length", "spikiness", "trend_strength", "periodicity", "smoothness", "discreteness")
PROBE_FEATURES = ("ssa_capture", "shapelet_var", "cp_var_red", "stl_real_period")
ALL_META_FEATURES = CORE_FEATURES + PROBE_FEATURES

_HERE = os.path.dirname(os.path.realpath(__file__))
DEFAULT_RESULTS_DIR = os.path.join(_HERE, "experiments", "results")
DEFAULT_DATA_DIR = os.path.abspath(os.path.join(_HERE, "..", "..", "data", "UCR"))
MODEL_SUFFIXES = ("", "_tcn", "_minirocket", "_disjointcnn_std_bs32")


@dataclass
class SelectionRecommendation:
    """Recommended CoDec decomposition, ranking, and diagnostic metadata."""

    decomposition: str
    ranking: list[tuple[str, float]]
    search_strategy: str
    features: dict[str, float]
    nearest_datasets: list[tuple[str, float]]
    note: str = ""


def _channel_features(x: np.ndarray) -> dict[str, float]:
    """Compute unsupervised signal characteristics matching ``experiments/analyze.py``."""
    x = np.asarray(x, dtype=np.float64)
    L, xc = len(x), x - np.mean(x)
    if xc.var() < 1e-12:
        return dict(
            spectral_entropy=0.0,
            periodicity=0.0,
            smoothness=1.0,
            trend_strength=0.0,
            abruptness=0.0,
            spikiness=0.0,
            discreteness=1.0,
        )
    power = np.abs(np.fft.rfft(xc))[1:] ** 2
    psum = float(power.sum())
    p = power / psum if psum > 1e-12 else np.full_like(power, 1.0 / max(len(power), 1))
    acf = np.fft.irfft(np.abs(np.fft.rfft(xc, 2 * L)) ** 2)[:L]
    acf /= max(float(acf[0]), 1e-12)
    w = max(3, L // 10)
    trend = np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    steps = np.sort(np.abs(np.diff(x)))[::-1]
    return dict(
        spectral_entropy=float(-(p * np.log(p + 1e-12)).sum() / max(np.log(len(p)), 1e-12)),
        periodicity=float(acf[4 : L // 2].max()) if L // 2 > 4 else 0.0,
        smoothness=float(acf[1]) if len(acf) > 1 else 1.0,
        trend_strength=float(np.clip(1.0 - np.var(x - trend) / xc.var(), 0.0, 1.0)),
        abruptness=float(steps[: max(1, len(steps) // 20)].sum() / max(float(steps.sum()), 1e-12)),
        spikiness=float(kurtosis(x - trend)),
        discreteness=float(1.0 - len(np.unique(np.round(x, 6))) / L),
    )


def extract_series_features(x: np.ndarray) -> dict[str, float]:
    """Channel-averaged unsupervised features for one series ``(L,)`` or ``(C, L)``."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        arr = arr.reshape(-1, arr.shape[-1])
    feats = pd.DataFrame([_channel_features(ch) for ch in arr]).mean().to_dict()
    return {**feats, "log_length": float(np.log10(arr.shape[1])), "n_channels": float(arr.shape[0])}


def _to_ncl(data) -> np.ndarray:
    """Normalize ``(L,)``, ``(N, L)``, ``(N, C, L)``, or ``[(x, y), ...]`` to ``(N, C, L)``."""
    if isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim == 1:
            return arr[None, None, :]
        if arr.ndim == 2:
            return arr[:, None, :]
        if arr.ndim == 3:
            return arr
        raise ValueError(f"Expected 1D, 2D, or 3D array, got shape {arr.shape}")
    if hasattr(data, "X"):
        return _to_ncl(np.asarray(data.X))
    items = list(data)
    if not items:
        raise ValueError("Dataset/series sequence cannot be empty")
    first = items[0]
    series = [np.asarray(it[0] if isinstance(it, (tuple, list)) and len(it) == 2 else it, dtype=np.float64)
              for it in items]
    stacked = np.stack(series)
    return _to_ncl(stacked)


def extract_probe_features(data, max_series: int = 30, seed: int = 0) -> dict[str, float]:
    """Unsupervised decomposition-landmarking probes on up to ``max_series`` series."""
    X = _to_ncl(data)
    n, c, _ = X.shape
    if n > max_series:
        idx = np.sort(np.random.RandomState(seed).choice(n, size=max_series, replace=False))
        X = X[idx]
    eig_dec, shp_dec, cp_dec = EigenDecomposer(), ShapeletDecomposer(), ChangepointDecomposer()
    ssa_vals, shp_vals, cp_vals, stl_vals = [], [], [], []
    ch_end = min(c, 3)
    for row in X:
        for ch in row[:ch_end]:
            var = float(np.var(ch)) + 1e-12
            ssa_vals.append(1.0 - float(np.var(eig_dec.decompose(ch)[-1])) / var)
            shp_vals.append(1.0 - float(np.var(shp_dec.decompose(ch)[-1])) / var)
            cc = cp_dec.decompose(ch)
            tot_ss = float(((ch - ch.mean()) ** 2).sum()) + 1e-12
            rem_ss = sum(float(((ch[seg != 0] - ch[seg != 0].mean()) ** 2).sum()) for seg in cc if np.any(seg != 0))
            cp_vals.append(1.0 - rem_ss / tot_ss)
            p = estimate_period(ch)
            stl_vals.append(1.0 if (p is not None and p > 4) else 0.0)
    return dict(
        ssa_capture=float(np.mean(ssa_vals)),
        shapelet_var=float(np.mean(shp_vals)),
        cp_var_red=float(np.mean(cp_vals)),
        stl_real_period=float(np.mean(stl_vals)),
    )


def extract_dataset_features(
    data,
    include_probes: bool = False,
    max_series: int = 250,
    seed: int = 0,
) -> dict[str, float]:
    """Extract dataset-level mean signal characteristics (and optional probes)."""
    X = _to_ncl(data)
    if len(X) > max_series:
        idx = np.sort(np.random.RandomState(seed).choice(len(X), size=max_series, replace=False))
        X_sub = X[idx]
    else:
        X_sub = X
    feats = pd.DataFrame([extract_series_features(row) for row in X_sub]).mean().to_dict()
    if include_probes:
        feats.update(extract_probe_features(X_sub, max_series=min(30, len(X_sub)), seed=seed))
    return {k: float(v) for k, v in feats.items()}


def _load_cached_train(dataset: str, data_dir: str = DEFAULT_DATA_DIR) -> np.ndarray | None:
    path = os.path.join(data_dir, dataset, f"{dataset}_TRAIN.npz")
    if os.path.exists(path):
        return np.asarray(np.load(path)["X"], dtype=np.float64)
    return None


def load_meta_dataset(
    results_dir: str | None = None,
    target: str = "win_rate",
    min_validity: float = 0.2,
    include_probes: bool = False,
    data_dir: str = DEFAULT_DATA_DIR,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Load dataset characteristics and target matrix ``(n_tasks, n_decomps)`` from results CSVs."""
    rdir = results_dir or DEFAULT_RESULTS_DIR
    if target not in ("win_rate", "utility"):
        raise ValueError("target must be 'win_rate' or 'utility'")

    probe_cache: dict[str, dict[str, float]] = {}
    meta_rows, y_rows, task_clfs = [], [], []
    for suf in MODEL_SUFFIXES:
        ch_path = os.path.join(rdir, f"dataset_characteristics{suf}.csv")
        by_path = os.path.join(rdir, f"decomposition_by_dataset{suf}.csv")
        pq_path = os.path.join(rdir, f"decomposition_per_query{suf}.csv")
        if not (os.path.exists(ch_path) and os.path.exists(by_path)):
            continue
        ch = pd.read_csv(ch_path).set_index("dataset")
        by = pd.read_csv(by_path)
        pq = pd.read_csv(pq_path) if (target == "utility" and os.path.exists(pq_path)) else None
        clf_name = "simplecnn" if suf == "" else suf.lstrip("_")

        for ds in ch.index:
            sub_by = by[by["dataset"] == ds]
            if sub_by["validity"].max() < min_validity:
                continue
            if target == "win_rate":
                vec = [float(sub_by[sub_by["decomposition"] == d]["win_rate"].iloc[0]) for d in DECOMPOSITIONS]
            else:
                if pq is None:
                    raise FileNotFoundError(f"Missing {pq_path} required for target='utility'")
                sub_pq = pq[pq["dataset"] == ds]
                vec = [float(sub_pq[f"u_{d}"].mean()) for d in DECOMPOSITIONS]
            row = ch.loc[ds].to_dict()
            row["dataset"] = ds
            row["classifier"] = clf_name
            if include_probes:
                if ds not in probe_cache:
                    arr = _load_cached_train(ds, data_dir)
                    if arr is None:
                        raise FileNotFoundError(f"Cached train split not found at {data_dir}/{ds}/{ds}_TRAIN.npz")
                    probe_cache[ds] = extract_probe_features(arr)
                row.update(probe_cache[ds])
            meta_rows.append(row)
            y_rows.append(vec)
            task_clfs.append(clf_name)

    if not meta_rows:
        raise FileNotFoundError(f"No valid CoDec summary CSVs found under {rdir}")
    meta_df = pd.DataFrame(meta_rows)
    return meta_df, np.asarray(y_rows, dtype=np.float64), task_clfs


class DecompositionMetaSelector:
    """Predicts relative decomposer performance from dataset signal features."""

    def __init__(
        self,
        model: str = "ridge",
        feature_set: str = "core",
        alpha: float = 10.0,
        n_neighbors: int = 6,
        min_validity: float = 0.2,
        high_channel_threshold: int = 15,
    ):
        if model not in ("ridge", "extratrees", "knn"):
            raise ValueError("model must be 'ridge', 'extratrees', or 'knn'")
        if feature_set not in ("core", "core+probes"):
            raise ValueError("feature_set must be 'core' or 'core+probes'")
        self.model_name = model
        self.feature_set = feature_set
        self.feature_names = list(ALL_META_FEATURES if feature_set == "core+probes" else CORE_FEATURES)
        self.alpha = alpha
        self.n_neighbors = n_neighbors
        self.min_validity = min_validity
        self.high_channel_threshold = high_channel_threshold
        self.scaler = StandardScaler()
        self.estimator = self._build_estimator()
        self.decompositions: tuple[str, ...] = DECOMPOSITIONS
        self._centroids: dict[str, np.ndarray] = {}

    def _build_estimator(self):
        if self.model_name == "ridge":
            return Ridge(alpha=self.alpha)
        if self.model_name == "extratrees":
            return ExtraTreesRegressor(n_estimators=200, max_depth=3, random_state=0)
        return KNeighborsRegressor(n_neighbors=self.n_neighbors, weights="distance")

    def fit(
        self,
        X_meta: np.ndarray,
        Y_scores: np.ndarray,
        dataset_names: list[str],
        decompositions: tuple[str, ...] = DECOMPOSITIONS,
    ) -> "DecompositionMetaSelector":
        """Fit on ``(n_tasks, n_features)`` and target scores ``(n_tasks, n_decomps)``."""
        X_arr = np.asarray(X_meta, dtype=np.float64)
        Y_arr = np.asarray(Y_scores, dtype=np.float64)
        Y_rel = Y_arr - Y_arr.mean(axis=1, keepdims=True)
        X_scaled = self.scaler.fit_transform(X_arr)
        self.estimator = self._build_estimator().fit(X_scaled, Y_rel)
        self.decompositions = tuple(decompositions)

        self._centroids = {}
        ds_series = pd.Series(dataset_names)
        for ds in ds_series.unique():
            mask = (ds_series == ds).to_numpy()
            self._centroids[str(ds)] = X_scaled[mask].mean(axis=0)
        return self

    @classmethod
    def from_results(
        cls,
        results_dir: str | None = None,
        model: str = "ridge",
        feature_set: str = "core",
        target: str = "win_rate",
        min_validity: float = 0.2,
        **kwargs,
    ) -> "DecompositionMetaSelector":
        """Load cross-dataset CSVs from ``results_dir`` and return a fitted selector."""
        include_probes = feature_set == "core+probes"
        meta_df, Y, _ = load_meta_dataset(
            results_dir=results_dir,
            target=target,
            min_validity=min_validity,
            include_probes=include_probes,
        )
        sel = cls(model=model, feature_set=feature_set, min_validity=min_validity, **kwargs)
        X_meta = meta_df[sel.feature_names].to_numpy(dtype=np.float64)
        return sel.fit(X_meta, Y, meta_df["dataset"].tolist(), DECOMPOSITIONS)

    def predict_from_features(self, feat_dict: dict[str, float]) -> SelectionRecommendation:
        """Recommend a decomposition and search strategy from precomputed features."""
        x_vec = np.array([[float(feat_dict[f]) for f in self.feature_names]], dtype=np.float64)
        x_scaled = self.scaler.transform(x_vec)
        scores = self.estimator.predict(x_scaled)[0]
        order = np.argsort(-scores, kind="stable")
        ranking = [(self.decompositions[i], float(scores[i])) for i in order]

        dists = [(ds, float(np.linalg.norm(x_scaled[0] - c))) for ds, c in self._centroids.items()]
        dists.sort(key=lambda item: item[1])

        n_channels = int(round(feat_dict.get("n_channels", 1)))
        if n_channels > self.high_channel_threshold:
            strategy = "single_feature"
            note = (
                f"High channel count ({n_channels} > {self.high_channel_threshold}): "
                "use search_strategy='single_feature' or scale max_iter with channels; "
                "standard NUN discrete search at max_iter=25 achieved <=17% validity on 61-ch Heartbeat."
            )
        else:
            strategy = "discrete"
            note = ""

        return SelectionRecommendation(
            decomposition=ranking[0][0],
            ranking=ranking,
            search_strategy=strategy,
            features=dict(feat_dict),
            nearest_datasets=dists[:3],
            note=note,
        )

    def predict(self, data, max_series: int = 250, seed: int = 0) -> SelectionRecommendation:
        """Extract features from ``data`` (series, array, or ``(x, y)`` pairs) and predict."""
        feats = extract_dataset_features(
            data,
            include_probes=(self.feature_set == "core+probes"),
            max_series=max_series,
            seed=seed,
        )
        return self.predict_from_features(feats)

    def feature_weights(self) -> pd.DataFrame | None:
        """Return Ridge coefficients ``(features x decomposers)`` or ExtraTrees importances."""
        if self.model_name == "ridge":
            return pd.DataFrame(self.estimator.coef_.T, index=self.feature_names, columns=list(self.decompositions))
        if self.model_name == "extratrees":
            return pd.DataFrame(
                {"importance": self.estimator.feature_importances_},
                index=self.feature_names,
            ).sort_values("importance", ascending=False)
        return None


def recommend_decomposition(
    data,
    model: str = "ridge",
    feature_set: str = "core",
    results_dir: str | None = None,
) -> SelectionRecommendation:
    """One-call helper: fit the meta-selector on stored results and recommend for ``data``."""
    return DecompositionMetaSelector.from_results(
        results_dir=results_dir,
        model=model,
        feature_set=feature_set,
    ).predict(data)
