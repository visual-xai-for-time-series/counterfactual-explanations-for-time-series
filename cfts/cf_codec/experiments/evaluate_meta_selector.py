"""Strict Leave-One-Dataset-Out (LODO) evaluation and sanity-check suite for
``cfts.cf_codec.meta_selector``.

Outputs under ``results/meta_selector/``:
- ``lodo_benchmark.csv``     cross-method comparison (SBS, Oracle, Ridge, ExtraTrees, kNN, Majority)
- ``lodo_per_dataset.csv``   per-(dataset, classifier) true best vs. LODO predictions
- ``ridge_weights.csv``      standardized Ridge coefficients (6 core features x 8 decomposers)
- ``meta_selector_lodo.png`` 2-panel summary figure (LODO performance + Ridge feature weights)
- ``report.md``              markdown summary of LODO metrics and sanity checks
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

import common
from cfts.cf_codec.meta_selector import (
    ALL_META_FEATURES,
    CORE_FEATURES,
    DECOMPOSITIONS,
    DecompositionMetaSelector,
    load_meta_dataset,
)

OUT_DIR = Path(common.RESULTS_DIR) / "meta_selector"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_FONT_DIR = Path(
    "/home/wiss/schlegel/miniconda/pkgs/r-rmarkdown-2.29-r43hc72bb7e_0/lib/R/library/rmarkdown/rmd/h/bootstrap/css/fonts"
)
if DEFAULT_FONT_DIR.is_dir():
    for fname in ("Raleway.ttf", "RalewayBold.ttf"):
        fp = DEFAULT_FONT_DIR / fname
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
    plt.rcParams["font.family"] = "Raleway"

BLUE, ORANGE, GREEN, GREY = "#2B6CB0", "#DD6B20", "#2F855A", "#8D99AE"


def _load_metric_matrices(meta_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(U, W, V, ND)`` matrices of shape ``(n_tasks, 8)`` aligned with ``meta_df``."""
    n = len(meta_df)
    U = np.zeros((n, len(DECOMPOSITIONS)), dtype=np.float64)
    W = np.zeros((n, len(DECOMPOSITIONS)), dtype=np.float64)
    V = np.zeros((n, len(DECOMPOSITIONS)), dtype=np.float64)
    ND = np.zeros((n, len(DECOMPOSITIONS)), dtype=np.float64)

    cache_by, cache_pq = {}, {}
    for idx, row in meta_df.iterrows():
        ds, clf = row["dataset"], row["classifier"]
        suf = "" if clf == "simplecnn" else f"_{clf}"
        if suf not in cache_by:
            cache_by[suf] = pd.read_csv(os.path.join(common.RESULTS_DIR, f"decomposition_by_dataset{suf}.csv"))
            cache_pq[suf] = pd.read_csv(os.path.join(common.RESULTS_DIR, f"decomposition_per_query{suf}.csv"))
        by = cache_by[suf]
        pq = cache_pq[suf]
        sub_pq = pq[pq["dataset"] == ds]
        for j, dec in enumerate(DECOMPOSITIONS):
            r_by = by[(by["dataset"] == ds) & (by["decomposition"] == dec)].iloc[0]
            W[idx, j] = float(r_by["win_rate"])
            V[idx, j] = float(r_by["validity"])
            ND[idx, j] = float(r_by["normalized_distance"])
            U[idx, j] = float(sub_pq[f"u_{dec}"].mean())
    return U, W, V, ND


def _summarize_picks(
    name: str,
    picks: list[int],
    U: np.ndarray,
    W: np.ndarray,
    V: np.ndarray,
    ND: np.ndarray,
    sbs_u: float,
    orc_u: float,
    sbs_w: float,
    orc_w: float,
) -> dict:
    idx = np.arange(len(picks))
    p = np.asarray(picks, dtype=int)
    mu = float(U[idx, p].mean())
    mw = float(W[idx, p].mean())
    mv = float(V[idx, p].mean())
    mnd = float(ND[idx, p].mean())
    top1 = float(np.mean([p[i] == int(np.argmax(W[i])) for i in range(len(p))]))
    top2 = float(np.mean([p[i] in np.argsort(-W[i])[:2] for i in range(len(p))]))
    return {
        "method": name,
        "mean_utility": mu,
        "utility_regret": orc_u - mu,
        "utility_gap_closed_pct": 100.0 * (mu - sbs_u) / max(orc_u - sbs_u, 1e-12),
        "mean_win_rate": mw,
        "win_rate_gap_closed_pct": 100.0 * (mw - sbs_w) / max(orc_w - sbs_w, 1e-12),
        "mean_nd": mnd,
        "mean_validity": mv,
        "top1_hit_rate": top1,
        "top2_hit_rate": top2,
    }


def main():
    meta_df, W, _ = load_meta_dataset(target="win_rate", include_probes=True)
    U, W_check, V, ND = _load_metric_matrices(meta_df)
    assert np.allclose(W, W_check)

    ds_arr = meta_df["dataset"].to_numpy()
    uniq_ds = list(dict.fromkeys(ds_arr))
    eig_idx = DECOMPOSITIONS.index("eigen")
    sbs_picks = [eig_idx] * len(meta_df)
    orc_u_picks = [int(np.argmax(U[i])) for i in range(len(meta_df))]
    orc_w_picks = [int(np.argmax(W[i])) for i in range(len(meta_df))]

    sbs_u = float(U[np.arange(len(meta_df)), sbs_picks].mean())
    orc_u = float(U[np.arange(len(meta_df)), orc_u_picks].mean())
    sbs_w = float(W[np.arange(len(meta_df)), sbs_picks].mean())
    orc_w = float(W[np.arange(len(meta_df)), orc_w_picks].mean())

    configs = [
        ("Ridge(a=10) [core]", "ridge", "core", W),
        ("ExtraTrees(d=3) [core]", "extratrees", "core", W),
        ("kNN(k=6) [core]", "knn", "core", W),
        ("Ridge(a=10) [core+probes]", "ridge", "core+probes", W),
        ("ExtraTrees(d=3) [core+probes]", "extratrees", "core+probes", W),
        ("Ridge(a=10) [core, U_rel]", "ridge", "core", U),
    ]

    # Majority baseline under LODO (most frequent winning decomposer in training tasks)
    maj_picks = [0] * len(meta_df)
    for held in uniq_ds:
        tr, te = ds_arr != held, ds_arr == held
        winners = [int(np.argmax(W[i])) for i in np.flatnonzero(tr)]
        maj = int(pd.Series(winners).mode().iloc[0])
        for i in np.flatnonzero(te):
            maj_picks[i] = maj

    bench_rows = [
        _summarize_picks("SBS (always eigen)", sbs_picks, U, W, V, ND, sbs_u, orc_u, sbs_w, orc_w),
        _summarize_picks("Per-dataset Majority (LODO)", maj_picks, U, W, V, ND, sbs_u, orc_u, sbs_w, orc_w),
    ]

    lodo_preds: dict[str, list[int]] = {}
    for label, model_name, feat_set, Y_target in configs:
        feat_cols = list(ALL_META_FEATURES if feat_set == "core+probes" else CORE_FEATURES)
        X_all = meta_df[feat_cols].to_numpy(dtype=np.float64)
        picks = [0] * len(meta_df)
        for held in uniq_ds:
            tr, te = ds_arr != held, ds_arr == held
            sel = DecompositionMetaSelector(model=model_name, feature_set=feat_set, alpha=10.0, n_neighbors=6)
            sel.fit(X_all[tr], Y_target[tr], ds_arr[tr].tolist(), DECOMPOSITIONS)
            for i in np.flatnonzero(te):
                fdict = {f: float(meta_df.iloc[i][f]) for f in feat_cols}
                fdict["n_channels"] = float(meta_df.iloc[i]["n_channels"])
                rec = sel.predict_from_features(fdict)
                picks[i] = DECOMPOSITIONS.index(rec.decomposition)
        lodo_preds[label] = picks
        bench_rows.append(_summarize_picks(label, picks, U, W, V, ND, sbs_u, orc_u, sbs_w, orc_w))

    bench_rows.append(_summarize_picks("Oracle (by win_rate)", orc_w_picks, U, W, V, ND, sbs_u, orc_u, sbs_w, orc_w))
    bench_rows.append(_summarize_picks("Oracle (by utility)", orc_u_picks, U, W, V, ND, sbs_u, orc_u, sbs_w, orc_w))
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(OUT_DIR / "lodo_benchmark.csv", index=False)

    # Per-(dataset, classifier) breakdown
    per_rows = []
    for i, row in meta_df.iterrows():
        rk = np.argsort(-W[i])
        per_rows.append({
            "dataset": row["dataset"],
            "classifier": row["classifier"],
            "true_best": DECOMPOSITIONS[rk[0]],
            "true_best_win_rate": float(W[i, rk[0]]),
            "true_second": DECOMPOSITIONS[rk[1]],
            "ridge_core_lodo": DECOMPOSITIONS[lodo_preds["Ridge(a=10) [core]"][i]],
            "extratrees_core_lodo": DECOMPOSITIONS[lodo_preds["ExtraTrees(d=3) [core]"][i]],
            "knn_core_lodo": DECOMPOSITIONS[lodo_preds["kNN(k=6) [core]"][i]],
            "ridge_probes_lodo": DECOMPOSITIONS[lodo_preds["Ridge(a=10) [core+probes]"][i]],
        })
    per_df = pd.DataFrame(per_rows)
    per_df.to_csv(OUT_DIR / "lodo_per_dataset.csv", index=False)

    # Full-fit Ridge weights for interpretability
    full_ridge = DecompositionMetaSelector.from_results(model="ridge", feature_set="core")
    weights_df = full_ridge.feature_weights()
    weights_df.to_csv(OUT_DIR / "ridge_weights.csv")

    # Sanity checks on all 9 real datasets + 3 synthetic regimes
    sanity_rows = []
    for ds in common.DATASETS:
        tr = common.load_split(ds, "train")
        rec = full_ridge.predict(tr.X)
        sanity_rows.append({
            "input": f"Real: {ds}",
            "n_channels": int(round(rec.features["n_channels"])),
            "length": int(round(10 ** rec.features["log_length"])),
            "recommended": rec.decomposition,
            "runner_up": rec.ranking[1][0],
            "search_strategy": rec.search_strategy,
            "nearest_1": f"{rec.nearest_datasets[0][0]} ({rec.nearest_datasets[0][1]:.2f})",
            "note": rec.note,
        })

    rng = np.random.RandomState(42)
    t_sine = np.linspace(0, 4 * np.pi, 200)
    synth_sine = np.stack([np.sin(t_sine + rng.uniform(0, 0.3)) + 0.02 * rng.randn(200) for _ in range(20)])
    t_long = np.arange(5000)
    synth_burst = []
    for _ in range(20):
        s = 0.25 * rng.randn(5000)
        for pos in rng.choice(range(100, 4600, 400), size=3, replace=False):
            s[pos : pos + 180] += 3.5 * rng.randn(180)
        synth_burst.append(s)
    synth_burst = np.stack(synth_burst)
    synth_64ch = rng.randn(10, 64, 400)

    for label, arr in [
        ("Synth: smooth sine (L=200)", synth_sine),
        ("Synth: long spiky bursts (L=5000)", synth_burst),
        ("Synth: 64-channel series (C=64, L=400)", synth_64ch),
    ]:
        rec = full_ridge.predict(arr)
        sanity_rows.append({
            "input": label,
            "n_channels": int(round(rec.features["n_channels"])),
            "length": int(round(10 ** rec.features["log_length"])),
            "recommended": rec.decomposition,
            "runner_up": rec.ranking[1][0],
            "search_strategy": rec.search_strategy,
            "nearest_1": f"{rec.nearest_datasets[0][0]} ({rec.nearest_datasets[0][1]:.2f})",
            "note": rec.note,
        })
    sanity_df = pd.DataFrame(sanity_rows)
    sanity_df.to_csv(OUT_DIR / "sanity_checks.csv", index=False)

    # 2-panel visualization
    plt.style.use("default")
    plt.rcParams.update({
        "font.size": 14,
        "axes.edgecolor": "#000000",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    if DEFAULT_FONT_DIR.is_dir():
        plt.rcParams["font.family"] = "Raleway"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.64, 6.4), layout="constrained", gridspec_kw={"width_ratios": [1.05, 1.15]})

    plot_methods = [
        "SBS (always eigen)",
        "Per-dataset Majority (LODO)",
        "Ridge(a=10) [core, U_rel]",
        "kNN(k=6) [core]",
        "ExtraTrees(d=3) [core]",
        "Ridge(a=10) [core+probes]",
        "Ridge(a=10) [core]",
    ]
    sub_b = bench_df.set_index("method").loc[plot_methods]
    y = np.arange(len(plot_methods))
    ax1.barh(y + 0.18, sub_b["utility_gap_closed_pct"], height=0.34, color=BLUE, label="Utility gap closed vs. SBS (%)")
    ax1.barh(y - 0.18, sub_b["top2_hit_rate"] * 100, height=0.34, color=GREEN, label="Top-2 decomposer hit rate (%)")
    ax1.axvline(0.0, color="#000000", linewidth=1.1)
    for yy, ug, t2 in zip(y, sub_b["utility_gap_closed_pct"], sub_b["top2_hit_rate"] * 100):
        ax1.text(ug + 1.5, yy + 0.18, f"{ug:+.1f}%", va="center", ha="left", fontsize=11)
        ax1.text(t2 + 1.5, yy - 0.18, f"{t2:.0f}%", va="center", ha="left", fontsize=11)
    ax1.set_yticks(y, plot_methods, fontsize=12)
    ax1.set_xlim(-14, 92)
    ax1.set_xlabel("Percentage (%)", fontsize=13)
    ax1.set_title(f"Strict LODO CV performance ({len(uniq_ds)} datasets, {len(meta_df)} tasks)", fontsize=15, fontweight=700, pad=28)
    ax1.grid(axis="x", color="#DDDDDD", linewidth=0.8)
    ax1.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.48, 1.08), fontsize=11)

    W_mat = weights_df[list(DECOMPOSITIONS)].to_numpy()
    lim = max(0.04, float(np.abs(W_mat).max()))
    im = ax2.imshow(W_mat, cmap="coolwarm", vmin=-lim, vmax=lim, aspect="auto")
    ax2.set_xticks(range(len(DECOMPOSITIONS)), DECOMPOSITIONS, rotation=30, ha="right", fontsize=12)
    ax2.set_yticks(range(len(CORE_FEATURES)), CORE_FEATURES, fontsize=12)
    for i in range(W_mat.shape[0]):
        for j in range(W_mat.shape[1]):
            ax2.text(j, i, f"{W_mat[i, j]:+.3f}", ha="center", va="center", fontsize=10, color="#000000")
    ax2.set_title("Standardized Ridge weights (predicted relative win rate)", fontsize=15, fontweight=700)
    fig.colorbar(im, ax=ax2, fraction=0.035, label="Ridge coef")

    fig.savefig(OUT_DIR / "meta_selector_lodo.png", dpi=200, facecolor="white")
    plt.close(fig)

    with open(OUT_DIR / "report.md", "w") as f:
        f.write("# Decomposition Meta-Selector — Strict LODO Evaluation\n\n")
        f.write(f"Evaluated across {len(uniq_ds)} informative datasets × {meta_df['classifier'].nunique()} classifiers ({len(meta_df)} tasks; datasets with max validity < 20% excluded).\n\n")
        f.write("## LODO Benchmark\n\n" + bench_df.to_markdown(index=False, floatfmt=".4f") + "\n\n")
        f.write("## Per-Dataset Predictions (LODO)\n\n" + per_df.to_markdown(index=False, floatfmt=".3f") + "\n\n")
        f.write("## Standardized Ridge Coefficients\n\n" + weights_df.to_markdown(floatfmt="+.4f") + "\n\n")
        f.write("## Sanity Checks (All 9 Datasets + 3 Synthetic Regimes)\n\n" + sanity_df.to_markdown(index=False) + "\n")

    print(bench_df.to_string(index=False))
    print("\n--- Ridge weights ---")
    print(weights_df.round(4).to_string())
    print("\n--- Sanity checks ---")
    print(sanity_df.drop(columns=["note"]).to_string(index=False))
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
