"""Generate consolidated baseline-comparison and clean timing figures for cfts/cf_codec/results/figures/."""

from __future__ import annotations

import os

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
EXP_RESULTS = os.path.join(SCRIPT_DIR, "results")
OUT_FIGS = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "results", "figures"))

DATASETS = ["CBF", "ECG5000", "FordA", "Yoga", "TwoPatterns", "FaultDetectionA", "FruitFlies", "Cricket", "Heartbeat"]
DATASET_SHORT = {
    "CBF": "CBF\n1x128",
    "ECG5000": "ECG5000\n1x140",
    "FordA": "FordA\n1x500",
    "Yoga": "Yoga\n1x426",
    "TwoPatterns": "TwoPat.\n1x128",
    "FaultDetectionA": "FaultDet.A\n1x5120",
    "FruitFlies": "FruitFlies\n1x5000",
    "Cricket": "Cricket\n6x1197",
    "Heartbeat": "Heartbeat\n61x405",
}


def _agg_5seed(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    per_seed = (
        df.groupby(["method", "seed"], as_index=False)
        .agg(
            validity=("validity_rate", "mean"),
            norm_dist=("normalized_distance_mean", "mean"),
            composite=("composite_score", "mean"),
        )
    )
    return (
        per_seed.groupby("method", as_index=False)
        .agg(
            validity_mean=("validity", "mean"),
            validity_std=("validity", "std"),
            nd_mean=("norm_dist", "mean"),
            nd_std=("norm_dist", "std"),
            comp_mean=("composite", "mean"),
            comp_std=("composite", "std"),
        )
    )


def make_baselines_figure() -> str:
    models = [
        ("SimpleCNN", os.path.join(EXP_RESULTS, "combined_baseline_runs.csv"), "#264653"),
        ("TCN", os.path.join(EXP_RESULTS, "combined_baseline_runs_tcn.csv"), "#2a9d8f"),
        ("DisjointCNN (std_bs32)", os.path.join(EXP_RESULTS, "combined_baseline_runs_disjointcnn_std_bs32.csv"), "#e76f51"),
    ]
    methods = [
        "codec_best", "codec_shapelet", "codec_changepoint", "codec_fourier", "codec_eigen", "codec_wavelet",
        "comte", "native_guide", "glacier", "tscf", "tsevo", "wachter",
    ]
    aggs = {name: _agg_5seed(path).set_index("method") for name, path, _ in models}

    plt.rcParams.update({"font.size": 11})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharex=True)
    panels = [
        ("validity_mean", "validity_std", "Validity rate ↑", (0.0, 1.08)),
        ("nd_mean", "nd_std", "Normalized distance ↓ (valid)", (0.0, 0.27)),
        ("comp_mean", "comp_std", "Composite score ↑", (0.0, 1.0)),
    ]

    x = np.arange(len(methods))
    width = 0.25

    for ax, (mcol, scol, title, ylim) in zip(axes, panels):
        for idx, (mname, _, color) in enumerate(models):
            tbl = aggs[mname]
            vals = [tbl.loc[m, mcol] for m in methods]
            errs = [tbl.loc[m, scol] for m in methods]
            ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width,
                yerr=errs,
                capsize=2,
                color=color,
                alpha=0.92,
                label=mname if ax is axes[0] else None,
                error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            )
        ax.axvline(5.5, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.set_axisbelow(True)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=32, ha="right")

    axes[0].set_ylabel("")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False, fontsize=11.5)
    fig.suptitle("CoDec vs. Counterfactual Baselines Across Three Classifiers (5-seed mean ± std, 9 datasets)",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.89])
    out_path = os.path.join(OUT_FIGS, "baselines_comparison.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_timing_figure() -> str:
    dec_df = pd.read_csv(os.path.join(EXP_RESULTS, "timing_benchmark", "decomposer_timings.csv"))
    sim_df = pd.read_csv(os.path.join(EXP_RESULTS, "timing_benchmark", "simplecnn_method_overall.csv"))
    dis_df = pd.read_csv(os.path.join(EXP_RESULTS, "timing_benchmark", "disjointcnn_method_overall.csv"))

    piv = dec_df.pivot(index="decomposer", columns="dataset", values="mean_ms")[DATASETS]
    piv["Macro Mean"] = piv.mean(axis=1)
    piv = piv.sort_values("Macro Mean", ascending=True)

    plt.rcParams.update({"font.size": 10.5})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 6.2), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Panel A: log heatmap of decomposer mean_ms
    mat = piv.values
    norm = LogNorm(vmin=max(0.08, float(mat.min())), vmax=float(mat.max()))
    im = ax1.imshow(mat, cmap="YlGnBu", norm=norm, aspect="auto")
    ax1.set_xticks(np.arange(len(piv.columns)))
    xlabels = [DATASET_SHORT.get(c, "Macro\nMean") for c in piv.columns]
    ax1.set_xticklabels(xlabels, fontsize=9)
    ax1.set_yticks(np.arange(len(piv.index)))
    ax1.set_yticklabels(piv.index, fontsize=10.5, fontweight="bold")
    ax1.axvline(len(DATASETS) - 0.5, color="white", linewidth=2.5)
    ax1.set_title("A. Decomposer Latency (mean ms / series, n=30, OMP=1)", fontweight="bold", pad=10)

    for r in range(mat.shape[0]):
        for c in range(mat.shape[1]):
            v = mat[r, c]
            txt = f"{v:.2f}" if v < 10 else (f"{v:.1f}" if v < 100 else f"{v:.0f}")
            rgba = im.cmap(norm(v))
            lum = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
            ax1.text(c, r, txt, ha="center", va="center", fontsize=8.5,
                     color="white" if lum < 0.52 else "#111111",
                     fontweight="bold" if c == mat.shape[1] - 1 else "normal")

    cbar = fig.colorbar(im, ax=ax1, fraction=0.032, pad=0.02)
    cbar.set_label("Mean ms / series (log scale)", fontsize=9.5)

    # Panel B: End-to-end latency horizontal grouped bars (SimpleCNN vs DisjointCNN)
    merged = sim_df[["method", "elapsed_mean_s"]].merge(
        dis_df[["method", "elapsed_mean_s"]], on="method", suffixes=("_simple", "_disjoint")
    )
    merged = merged.sort_values("elapsed_mean_s_simple", ascending=True).reset_index(drop=True)

    y = np.arange(len(merged))
    h = 0.36
    is_codec = merged["method"].str.startswith("codec_")

    sim_colors = ["#1b9e77" if c else "#d95f02" for c in is_codec]
    dis_colors = ["#66c2a5" if c else "#fc8d62" for c in is_codec]

    bars1 = ax2.barh(y - h / 2, merged["elapsed_mean_s_simple"], height=h, color=sim_colors,
                     edgecolor="#222222", linewidth=0.4, label="SimpleCNN (serialized, OMP=1)")
    bars2 = ax2.barh(y + h / 2, merged["elapsed_mean_s_disjoint"], height=h, color=dis_colors,
                     edgecolor="#222222", linewidth=0.4, hatch="//", label="DisjointCNN (5-seed, OMP=1)")

    ax2.set_xscale("log")
    ax2.set_xlim(0.01, 32.0)
    ax2.set_yticks(y)
    ax2.set_yticklabels(merged["method"], fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean time per query in seconds (log scale, lower is better)", fontsize=10)
    ax2.set_title("B. End-to-End Query Latency (CoDec green vs. baselines orange)", fontweight="bold", pad=10)
    ax2.grid(axis="x", which="both", linestyle=":", alpha=0.55)
    ax2.set_axisbelow(True)

    for b1, b2 in zip(bars1, bars2):
        v1, v2 = b1.get_width(), b2.get_width()
        vmax = max(v1, v2)
        y_mid = (b1.get_y() + b2.get_y() + h) / 2
        ax2.text(vmax * 1.12, y_mid, f"{v1:.3f}s / {v2:.3f}s", va="center", ha="left", fontsize=8.0, color="#222222")

    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, fontsize=9)

    plt.tight_layout()
    out_path = os.path.join(OUT_FIGS, "timing_benchmark.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    os.makedirs(OUT_FIGS, exist_ok=True)
    p1 = make_baselines_figure()
    p2 = make_timing_figure()
    print("Generated:", p1)
    print("Generated:", p2)


if __name__ == "__main__":
    main()
