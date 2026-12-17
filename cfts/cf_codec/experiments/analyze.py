"""Cross-dataset analysis of the CoDec results: combined summaries, and which
decomposition works for which data characteristics.

Every metric is computed per run (seed) and reported as mean ± standard
deviation over the runs found under ``results/<dataset>_<kind>/seed*/``.

Per query, every decomposition config (``DECOMPOSITION_CONFIGS``, all on the
same NUN + Hungarian stack) gets a utility ``u = validity * (1 - normalized_distance)``.
The query's *winner* is the decomposition with the highest utility (ties
share the win; queries no decomposition explains have no winner).

Characteristics are computed from the query series itself (mean over channels):

- ``spectral_entropy``  flatness of the power spectrum (0 = one tone, 1 = white noise)
- ``periodicity``       highest autocorrelation at lags 4 .. L/2
- ``smoothness``        lag-1 autocorrelation
- ``trend_strength``    variance share of a moving-average trend (window L/10)
- ``abruptness``        share of total variation in the largest 5% of steps (jumps, pulses)
- ``spikiness``         excess kurtosis of the detrended series
- ``discreteness``      1 - (#distinct values / L)
- ``log_length``, ``n_channels``
plus, per dataset only, ``locality``: Gini coefficient over time of the
per-time-step ANOVA F statistic between classes on the train split (high =
the class difference sits in a few time steps).

Outputs (``results/``): ``combined_ablation_summary.csv`` and
``combined_baseline_summary.csv`` (mean and ``*_std`` over runs; the per-run rows
are in ``combined_*_runs.csv``), ``dataset_characteristics.csv``,
``decomposition_per_query.csv``, ``decomposition_by_dataset.csv``,
``decomposition_correlations.csv``, ``decomposition_winrate.png``,
``decomposition_correlations.png`` and ``analysis.md``.

Usage:
    python analyze.py [--model-tag simplecnn]
"""

from __future__ import annotations

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kurtosis, spearmanr
from sklearn.tree import DecisionTreeClassifier, export_text

import common
from decomposition_compare_ucr import DECOMPOSITION_CONFIGS

FEATURES = ["spectral_entropy", "periodicity", "smoothness", "trend_strength", "abruptness", "spikiness",
            "discreteness", "log_length", "n_channels"]
DECOMPOSITIONS = list(DECOMPOSITION_CONFIGS)
MIN_VALIDITY = 0.2


# ---------------------------------------------------------------------------
# Characteristics
# ---------------------------------------------------------------------------

def _channel_features(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    L, xc = len(x), x - x.mean()
    if xc.var() < 1e-12:
        return dict(spectral_entropy=0.0, periodicity=0.0, smoothness=1.0, trend_strength=0.0, abruptness=0.0,
                    spikiness=0.0, discreteness=1.0)
    power = np.abs(np.fft.rfft(xc))[1:] ** 2
    p = power / power.sum()
    acf = np.fft.irfft(np.abs(np.fft.rfft(xc, 2 * L)) ** 2)[:L]
    acf /= acf[0]
    w = max(3, L // 10)
    trend = np.convolve(np.pad(x, (w // 2, w - 1 - w // 2), mode="edge"), np.ones(w) / w, mode="valid")
    steps = np.sort(np.abs(np.diff(x)))[::-1]
    return dict(
        spectral_entropy=float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))),
        periodicity=float(acf[4 : L // 2].max()) if L // 2 > 4 else 0.0,
        smoothness=float(acf[1]),
        trend_strength=float(np.clip(1 - np.var(x - trend) / xc.var(), 0, 1)),
        abruptness=float(steps[: max(1, len(steps) // 20)].sum() / max(steps.sum(), 1e-12)),
        spikiness=float(kurtosis(x - trend)),
        discreteness=float(1 - len(np.unique(np.round(x, 6))) / L),
    )


def series_features(x: np.ndarray) -> dict:
    x = np.asarray(x).reshape(-1, np.shape(x)[-1])
    feats = pd.DataFrame([_channel_features(c) for c in x]).mean().to_dict()
    return {**feats, "log_length": float(np.log10(x.shape[1])), "n_channels": x.shape[0]}


def locality(train) -> float:
    """Gini coefficient over time of the between-class F statistic."""
    X, y = np.asarray(train.X, dtype=np.float64), common.labels_of(train)
    with np.errstate(all="ignore"):
        F = np.nan_to_num(f_oneway(*[X[y == c] for c in np.unique(y)], axis=0).statistic).mean(axis=0)
    F = np.sort(F)
    n = len(F)
    return float((2 * np.arange(1, n + 1) - n - 1) @ F / (n * F.sum())) if F.sum() > 0 else 0.0


# ---------------------------------------------------------------------------
# Loading results
# ---------------------------------------------------------------------------

def load(kind: str, tag: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-query results and per-run summaries of every dataset and seed."""
    results, summaries = [], []
    for d in common.DATASETS:
        folders = sorted(glob.glob(os.path.join(common.results_dir(d, kind, tag), "seed*", "summary.csv")))
        if not folders:
            print(f"  (no {kind} results for {d})")
        for path in folders:
            results.append(pd.read_csv(os.path.join(os.path.dirname(path), "results.csv")))
            summaries.append(pd.read_csv(path))
    return pd.concat(results, ignore_index=True), pd.concat(summaries, ignore_index=True)


def mean_std(runs: pd.DataFrame, keys: list, order: dict | None = None) -> pd.DataFrame:
    """Mean over runs of every numeric column, plus ``<column>_std`` (sample std; 0 for one run)."""
    num = [c for c in runs.select_dtypes("number").columns if c not in keys + ["seed"]]
    g = runs.groupby(keys, sort=False)[num]
    out = g.mean().join(g.std(ddof=1).fillna(0.0).add_suffix("_std")).join(g.size().rename("n_runs"))
    return out.reset_index()


def pm(mean: pd.Series, std: pd.Series, digits: int = 3) -> pd.Series:
    """``mean ± std`` strings for markdown tables."""
    return [("–" if pd.isna(m) else f"{m:.{digits}f} ± {s:.{digits}f}") for m, s in zip(mean, std)]


def per_query(ablation: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, query): characteristics, utility per decomposition, winners."""
    to_dec = {v: k for k, v in DECOMPOSITION_CONFIGS.items()}
    df = ablation[ablation["config"].isin(to_dec)].copy()
    df["decomposition"] = df["config"].map(to_dec)
    df["utility"] = df["validity"] * (1 - df["normalized_distance"].fillna(1.0))
    keys = ["dataset", "seed", "sample_idx"]
    util = df.pivot_table(index=keys, columns="decomposition", values="utility")
    util = util[[d for d in DECOMPOSITIONS if d in util]]
    rows = []
    for dataset, group in util.groupby(level=0):
        test = common.load_split(dataset, "test")
        feats = {idx: series_features(test[idx][0]) for idx in group.index.get_level_values("sample_idx").unique()}
        rows += [{"dataset": dataset, "seed": seed, "sample_idx": idx, **feats[idx]} for _, seed, idx in group.index]
    correct = df.groupby(keys)["correct"].first().reset_index()
    out = (pd.DataFrame(rows).merge(correct, on=keys)
           .merge(util.add_prefix("u_").reset_index(), on=keys))
    U = out[[f"u_{d}" for d in util.columns]].to_numpy()
    best = np.nanmax(U, axis=1, keepdims=True)
    wins = (U >= best - 1e-12) & (best > 0)
    out[[f"win_{d}" for d in util.columns]] = wins / np.maximum(wins.sum(axis=1, keepdims=True), 1)
    out["winner"] = np.where(best[:, 0] > 0, np.array(util.columns)[np.nanargmax(np.nan_to_num(U, nan=-1), axis=1)], "none")
    return out


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def by_dataset_runs(pq: pd.DataFrame, ablation: pd.DataFrame) -> pd.DataFrame:
    """One row per (dataset, seed, decomposition)."""
    to_dec = {v: k for k, v in DECOMPOSITION_CONFIGS.items()}
    df = ablation[ablation["config"].isin(to_dec)]
    rows = []
    for (dataset, seed, config), g in df.groupby(["dataset", "seed", "config"]):
        dec, v = to_dec[config], g[g["validity"] == 1]
        q = pq[(pq["dataset"] == dataset) & (pq["seed"] == seed)]
        rows.append({"dataset": dataset, "seed": seed, "decomposition": dec, "validity": g["validity"].mean(),
                     "normalized_distance": v["normalized_distance"].mean(),
                     "unchanged_points": v["sparsity_pct"].mean(), "elapsed": g["elapsed"].mean(),
                     "win_rate": q[f"win_{dec}"].mean()})
    return pd.DataFrame(rows)


def correlations(pq: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between each characteristic and each decomposition's
    utility relative to the mean over decompositions, pooled over queries and
    within datasets (characteristics and relative utility ranked per dataset)."""
    decs = [d for d in DECOMPOSITIONS if f"u_{d}" in pq]
    U = pq[[f"u_{d}" for d in decs]]
    rel = U.sub(U.mean(axis=1), axis=0)
    rows = []
    for f in FEATURES:
        for d in decs:
            pooled = spearmanr(pq[f], rel[f"u_{d}"], nan_policy="omit")
            within_x = pq.groupby("dataset")[f].rank(pct=True)
            within_y = rel[f"u_{d}"].groupby(pq["dataset"]).rank(pct=True)
            within = spearmanr(within_x, within_y, nan_policy="omit")
            rows.append({"feature": f, "decomposition": d, "rho_pooled": pooled.statistic, "p_pooled": pooled.pvalue,
                         "rho_within": within.statistic, "p_within": within.pvalue})
    return pd.DataFrame(rows)


def tree_rules(pq: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Depth-3 tree predicting the winning decomposition from characteristics,
    with leave-one-dataset-out accuracy vs. always predicting the most
    frequent winner of the training datasets."""
    data = pq[pq["winner"] != "none"]
    if data["dataset"].nunique() < 2:
        return "(needs at least two datasets)\n", pd.DataFrame(columns=["held_out", "tree_accuracy", "majority_accuracy"])
    X, y = data[FEATURES].fillna(0).to_numpy(), data["winner"].to_numpy()
    rows = []
    for held in data["dataset"].unique():
        tr, te = data["dataset"].to_numpy() != held, data["dataset"].to_numpy() == held
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(X[tr], y[tr])
        majority = pd.Series(y[tr]).mode()[0]
        # A query can have several winners (ties): a prediction counts if it is any of them.
        wins = data.loc[te, [f"win_{d}" for d in DECOMPOSITIONS if f"win_{d}" in data]].to_numpy() > 0
        cols = [d for d in DECOMPOSITIONS if f"win_{d}" in data]
        hit = lambda preds: float(np.mean([w[cols.index(p)] for w, p in zip(wins, preds)]))  # noqa: E731
        rows.append({"held_out": held, "n": int(te.sum()), "tree_accuracy": hit(clf.predict(X[te])),
                     "majority": majority, "majority_accuracy": hit([majority] * te.sum())})
    clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=20, random_state=0).fit(X, y)
    return export_text(clf, feature_names=FEATURES, decimals=2), pd.DataFrame(rows)


def plot_winrate(table: pd.DataFrame, chars: pd.DataFrame, path: str) -> None:
    pivot = table.pivot(index="dataset", columns="decomposition", values="win_rate")
    pivot = pivot.loc[[d for d in common.DATASETS if d in pivot.index], [d for d in DECOMPOSITIONS if d in pivot]]
    std = table.pivot(index="dataset", columns="decomposition", values="win_rate_std").loc[pivot.index, pivot.columns]
    fig, ax = plt.subplots(figsize=(1.3 * pivot.shape[1] + 4, 0.8 * pivot.shape[0] + 2))
    im = ax.imshow(pivot.to_numpy(), cmap="Blues", vmin=0, vmax=max(0.5, np.nanmax(pivot.to_numpy())))
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=35, ha="right")
    labels = [f"{d}  (L={round(10 ** chars.loc[d, 'log_length'])}, C={int(chars.loc[d, 'n_channels'])})" for d in pivot.index]
    ax.set_yticks(range(pivot.shape[0]), labels)
    for (i, j), v in np.ndenumerate(pivot.to_numpy()):
        ax.text(j, i, f"{v:.2f}\n±{std.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if v > 0.6 * im.get_clim()[1] else "#222222")
    ax.grid(False)
    ax.set_title("Share of queries on which each decomposition gives the best CF (mean ± std over runs)")
    fig.colorbar(im, ax=ax, fraction=0.03, label="win rate")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_correlations(corr: pd.DataFrame, path: str) -> None:
    pivot = corr.pivot(index="feature", columns="decomposition", values="rho_within")
    per_dataset = {"log_length", "n_channels"}  # constant within a dataset
    pivot = pivot.loc[[f for f in FEATURES if f not in per_dataset and f in pivot.index],
                      [d for d in DECOMPOSITIONS if d in pivot]]
    lim = max(0.2, float(np.nanmax(np.abs(pivot.to_numpy()))))
    fig, ax = plt.subplots(figsize=(1.1 * pivot.shape[1] + 3, 0.6 * pivot.shape[0] + 2))
    im = ax.imshow(pivot.to_numpy(), cmap="coolwarm", vmin=-lim, vmax=lim)
    ax.set_xticks(range(pivot.shape[1]), pivot.columns, rotation=35, ha="right")
    ax.set_yticks(range(pivot.shape[0]), pivot.index)
    for (i, j), v in np.ndenumerate(pivot.to_numpy()):
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=11, color="#222222")
    ax.grid(False)
    ax.set_title("Within-dataset Spearman ρ: characteristic vs. relative utility")
    fig.colorbar(im, ax=ax, fraction=0.03, label="ρ")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def _md(df: pd.DataFrame, digits: int = 3) -> str:
    return df.to_markdown(index=False, floatfmt=f".{digits}f")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-tag", default="simplecnn")
    args = parser.parse_args()
    out = common.RESULTS_DIR
    suffix = "" if args.model_tag == "simplecnn" else f"_{args.model_tag}"

    ablation, ablation_runs = load("codec_ablation", args.model_tag)
    ablation_runs.to_csv(os.path.join(out, f"combined_ablation_runs{suffix}.csv"), index=False)
    ablation_summary = mean_std(ablation_runs, ["dataset", "config"])
    ablation_summary.to_csv(os.path.join(out, f"combined_ablation_summary{suffix}.csv"), index=False)
    try:
        _, baseline_runs = load("baseline_compare", args.model_tag)
        baseline_runs.to_csv(os.path.join(out, f"combined_baseline_runs{suffix}.csv"), index=False)
        baseline_summary = mean_std(baseline_runs, ["dataset", "method"])
        configs = baseline_runs.groupby("dataset")["codec_config"].agg(lambda s: ", ".join(sorted(set(s))))
        baseline_summary["codec_config"] = baseline_summary["dataset"].map(configs)
        baseline_summary.to_csv(os.path.join(out, f"combined_baseline_summary{suffix}.csv"), index=False)
    except ValueError:
        baseline_runs = baseline_summary = None
    seeds = sorted(ablation_runs["seed"].unique())

    print("Computing characteristics ...")
    pq = per_query(ablation)
    pq.to_csv(os.path.join(out, f"decomposition_per_query{suffix}.csv"), index=False)
    chars = pq.groupby("dataset")[FEATURES].mean()
    meta = []
    for d in chars.index:
        train = common.load_split(d, "train")
        counts = np.asarray(train.y).sum(axis=0)
        f1 = ablation_runs.loc[ablation_runs["dataset"] == d, "classifier_macro_f1"].iloc[0]
        meta.append({"dataset": d, "n_classes": len(counts), "n_train": len(train),
                     "imbalance": counts.max() / counts.min(), "locality": locality(train), "classifier_macro_f1": f1})
    chars = chars.join(pd.DataFrame(meta).set_index("dataset"))
    chars = chars.loc[[d for d in common.DATASETS if d in chars.index]]
    chars.reset_index().to_csv(os.path.join(out, f"dataset_characteristics{suffix}.csv"), index=False)

    runs = by_dataset_runs(pq, ablation)
    table = mean_std(runs, ["dataset", "decomposition"])
    table.to_csv(os.path.join(out, f"decomposition_by_dataset{suffix}.csv"), index=False)
    # Datasets where no decomposition finds valid CFs say nothing about decompositions.
    best_validity = table.groupby("dataset")["validity"].max()
    excluded = sorted(best_validity[best_validity < MIN_VALIDITY].index)
    informative = pq[~pq["dataset"].isin(excluded)]
    corr = correlations(informative)
    corr.to_csv(os.path.join(out, f"decomposition_correlations{suffix}.csv"), index=False)
    rules, loo = tree_rules(informative)
    plot_winrate(table, chars, os.path.join(out, f"decomposition_winrate{suffix}.png"))
    plot_correlations(corr, os.path.join(out, f"decomposition_correlations{suffix}.png"))

    # Dataset-level: correlation (n = #datasets) between a characteristic and a decomposition's mean win rate.
    win = table.pivot(index="dataset", columns="decomposition", values="win_rate").loc[chars.index]
    ds_chars = chars.drop(index=excluded)
    ds_corr = pd.DataFrame({d: [spearmanr(ds_chars[f], win.loc[ds_chars.index, d]).statistic for f in FEATURES + ["locality"]]
                            for d in DECOMPOSITIONS if d in win.columns}, index=FEATURES + ["locality"])
    ds_corr.index.name = "feature"

    # Overall: per run, the mean over datasets; then mean ± std over runs.
    per_run = runs.groupby(["seed", "decomposition"])[["validity", "normalized_distance", "win_rate"]].mean()
    overall = mean_std(per_run.reset_index(), ["decomposition"])
    run_best = (runs[~runs["dataset"].isin(excluded)].pivot_table(index=["seed", "dataset"], columns="decomposition",
                                                                  values="win_rate").idxmax(axis=1))
    overall["datasets_won"] = overall["decomposition"].map(
        lambda d: (run_best == d).groupby(level="seed").sum().mean())
    overall = overall.sort_values("win_rate", ascending=False)

    winners = win.idxmax(axis=1).rename("best_decomposition").to_frame()
    winners["win_rate"] = pm(win.max(axis=1), [table.set_index(["dataset", "decomposition"]).loc[(d, b), "win_rate_std"]
                                               for d, b in winners["best_decomposition"].items()], 2)
    best_per_run = runs.pivot_table(index=["dataset", "seed"], columns="decomposition", values="win_rate").idxmax(axis=1)
    winners["runs_best"] = [f"{int((best_per_run.loc[d] == b).sum())}/{len(best_per_run.loc[d])}"
                            for d, b in winners["best_decomposition"].items()]
    win_correct = pq[pq["correct"]].groupby("dataset")[[f"win_{d}" for d in DECOMPOSITIONS]].mean()
    winners["best_on_correct_queries"] = win_correct.idxmax(axis=1).str.removeprefix("win_")
    winners.loc[excluded, ["best_decomposition", "best_on_correct_queries", "runs_best"]] = "none (excluded)"
    sig = corr[(corr["p_within"] < 0.01) & (corr["rho_within"].abs() >= 0.15)].sort_values("rho_within", key=abs,
                                                                                            ascending=False)

    def fmt(df, cols, keys, digits=3):
        res = df[keys].copy()
        for c in cols:
            res[c] = pm(df[c], df[f"{c}_std"], digits)
        return _md(res)

    with open(os.path.join(out, f"analysis{suffix}.md"), "w") as f:
        f.write(f"# CoDec analysis ({args.model_tag})\n\n")
        f.write(f"{len(seeds)} runs (seeds {', '.join(map(str, seeds))}); values are mean ± std over runs. "
                f"{len(pq)} query-runs over {pq['dataset'].nunique()} datasets; "
                f"{(pq['winner'] == 'none').mean():.1%} have no valid CF from any decomposition.\n\n")
        if excluded:
            f.write(f"Excluded from the correlations and the decision tree (no decomposition reaches "
                    f"{MIN_VALIDITY:.0%} validity): {', '.join(excluded)}.\n\n")
        f.write("## Dataset characteristics\n\n" + _md(chars.reset_index(), 2) + "\n\n")
        f.write("## Decompositions overall (mean over datasets)\n\n"
                + fmt(overall, ["validity", "normalized_distance", "win_rate"], ["decomposition", "datasets_won"]) + "\n\n")
        f.write("## Best decomposition per dataset\n\n" + _md(winners.reset_index()) + "\n\n")
        f.write("## Per dataset\n\n" + fmt(table.sort_values(["dataset", "decomposition"]),
                                             ["validity", "normalized_distance", "unchanged_points", "elapsed", "win_rate"],
                                             ["dataset", "decomposition"]) + "\n\n")
        f.write("## Dataset-level Spearman ρ (characteristic vs. mean win rate)\n\n" + _md(ds_corr.reset_index(), 2) + "\n\n")
        f.write("## Query-level correlations (within dataset, p < 0.01, |ρ| ≥ 0.15)\n\n" + _md(sig, 3) + "\n\n")
        f.write("## Decision tree for the winning decomposition\n\n```\n" + rules + "```\n\n")
        f.write("Leave-one-dataset-out accuracy:\n\n" + _md(loo) + "\n\n")
        f.write(f"Mean: tree {loo.tree_accuracy.mean():.3f} vs. majority {loo.majority_accuracy.mean():.3f}\n\n")
        metrics = ["validity_rate", "normalized_distance_mean", "sparsity_mean", "elapsed_mean", "composite_score"]
        f.write("## CoDec ablation (all configs)\n\n" + fmt(ablation_summary, metrics[:2] + [
            "n_components_changed_mean"] + metrics[2:], ["dataset", "config"]) + "\n\n")
        if baseline_runs is not None:
            per_run = baseline_runs.groupby(["seed", "method"])[metrics].mean().reset_index()
            ranking = mean_std(per_run, ["method"]).sort_values("composite_score", ascending=False)
            f.write("## Methods vs. baselines (mean over datasets)\n\n" + fmt(ranking, metrics, ["method"]) + "\n\n")
            f.write("## Baselines\n\n" + fmt(baseline_summary, metrics, ["dataset", "method", "codec_config"]) + "\n")
    print(open(os.path.join(out, f"analysis{suffix}.md")).read())


if __name__ == "__main__":
    main()
