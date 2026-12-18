"""Clean single-threaded timing benchmark for CoDec decomposers and counterfactual baselines.

Run strictly serialized on an idle GPU with single-threaded BLAS/OpenMP so neither
thread oversubscription nor concurrent GPU jobs skew latency measurements:

    CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      python benchmark_timing.py
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

import common
from cfts.cf_codec.decompositions import DECOMPOSERS, make_decomposer
from compare_ucr import METHOD_ORDER

DEFAULT_OUT_DIR = os.path.join(common.RESULTS_DIR, "timing_benchmark")


def _decompose_series(dec, x: np.ndarray) -> tuple[float, float, float]:
    arr = np.asarray(x, dtype=np.float32)
    arr = arr.reshape(-1, arr.shape[-1])
    t0 = time.perf_counter()
    comps_per_ch = [dec.decompose(ch) for ch in arr]
    dt = time.perf_counter() - t0
    max_err = max(float(np.max(np.abs(c.sum(axis=0) - ch))) for c, ch in zip(comps_per_ch, arr))
    mean_n_comp = float(np.mean([len(c) for c in comps_per_ch]))
    return dt, mean_n_comp, max_err


def run_decomposers(out_dir: str, n_dec: int = 30) -> pd.DataFrame:
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for ds in common.DATASETS:
        test = common.load_split(ds, "test")
        indices = common.query_subset(ds, test, n_dec, seed=13)
        series_list = [np.asarray(test[i][0], dtype=np.float32) for i in indices]
        shape = np.asarray(series_list[0]).reshape(-1, np.shape(series_list[0])[-1]).shape
        n_channels, length = int(shape[0]), int(shape[1])
        print(f"[Decomposers] {ds} ({n_channels} ch x {length}, n={len(series_list)})", flush=True)

        for name in DECOMPOSERS:
            dec = make_decomposer(name)
            _decompose_series(dec, series_list[0])  # warmup
            times_ms, n_comps, max_errs = [], [], []
            for x in series_list:
                dt, nc, err = _decompose_series(dec, x)
                times_ms.append(dt * 1000.0)
                n_comps.append(nc)
                max_errs.append(err)
            arr_ms = np.asarray(times_ms, dtype=np.float64)
            mean_ms = float(arr_ms.mean())
            rows.append({
                "dataset": ds,
                "n_channels": n_channels,
                "length": length,
                "decomposer": name,
                "n_series": len(series_list),
                "mean_ms": mean_ms,
                "median_ms": float(np.median(arr_ms)),
                "p95_ms": float(np.percentile(arr_ms, 95)),
                "series_per_sec": 1000.0 / mean_ms if mean_ms > 0 else np.nan,
                "mean_n_components": float(np.mean(n_comps)),
                "max_recon_err": float(np.max(max_errs)),
            })
            print(
                f"  {name:12s}: mean={mean_ms:7.3f} ms  median={np.median(arr_ms):7.3f} ms"
                f"  comps={np.mean(n_comps):4.1f}  max_err={np.max(max_errs):.2e}",
                flush=True,
            )

    df = pd.DataFrame(rows)
    out_path = os.path.join(out_dir, "decomposer_timings.csv")
    df.to_csv(out_path, index=False)
    print(f"Saved decomposer timings to {out_path}", flush=True)
    return df


def run_simplecnn(out_dir: str, n_samples: int = 50, resume: bool = False) -> None:
    base_dir = os.path.join(out_dir, "simplecnn")
    os.makedirs(base_dir, exist_ok=True)
    compare_script = os.path.join(common.SCRIPT_DIR, "compare_ucr.py")

    for i, ds in enumerate(common.DATASETS, 1):
        ds_dir = os.path.join(base_dir, ds.lower())
        summary_path = os.path.join(ds_dir, "summary.csv")
        if resume and os.path.exists(summary_path):
            print(f"[SimpleCNN {i}/{len(common.DATASETS)}] {ds}: skipping (already exists)", flush=True)
            continue
        cmd = [
            sys.executable,
            compare_script,
            "--dataset", ds,
            "--seed", "13",
            "--n-samples", str(n_samples),
            "--model", "simplecnn",
            "--out-dir", ds_dir,
        ]
        print(f"[SimpleCNN {i}/{len(common.DATASETS)}] Running serialized benchmark on {ds} (n={n_samples})...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, cwd=common.SCRIPT_DIR, check=True)
        print(f"[SimpleCNN {i}/{len(common.DATASETS)}] {ds} finished in {time.perf_counter() - t0:.1f} s", flush=True)


def _format_df_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False)


def build_report(out_dir: str) -> None:
    lines = ["# CoDec Clean Single-Threaded Timing Benchmark Report", ""]
    lines.append(
        "Executed serialized (1 process at a time) under "
        "`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`."
    )
    lines.append("")

    # 1. Decomposer micro-benchmark
    dec_path = os.path.join(out_dir, "decomposer_timings.csv")
    if os.path.exists(dec_path):
        dec_df = pd.read_csv(dec_path)
        pivot_ms = dec_df.pivot(index="decomposer", columns="dataset", values="mean_ms")
        cols = [d for d in common.DATASETS if d in pivot_ms.columns]
        pivot_ms = pivot_ms[cols].reindex([d for d in DECOMPOSERS if d in pivot_ms.index])
        pivot_ms["macro_mean_ms"] = pivot_ms[cols].mean(axis=1)
        pivot_ms["max_recon_err"] = dec_df.groupby("decomposer")["max_recon_err"].max().reindex(pivot_ms.index)
        pivot_disp = pivot_ms.reset_index().copy()
        for c in cols + ["macro_mean_ms"]:
            pivot_disp[c] = pivot_disp[c].map(lambda v: f"{v:.3f}")
        pivot_disp["max_recon_err"] = pivot_disp["max_recon_err"].map(lambda v: f"{v:.2e}")
        lines += ["## 1. Decomposer Micro-Benchmark (mean ms / full series, n=30)", "", _format_df_table(pivot_disp), ""]

    # 2. SimpleCNN clean serialized timing benchmark
    res_paths = sorted(glob.glob(os.path.join(out_dir, "simplecnn", "*", "results.csv")))
    sum_paths = sorted(glob.glob(os.path.join(out_dir, "simplecnn", "*", "summary.csv")))
    if res_paths and sum_paths:
        raw_df = pd.concat([pd.read_csv(p) for p in res_paths], ignore_index=True)
        sum_df = pd.concat([pd.read_csv(p) for p in sum_paths], ignore_index=True)
        med = (
            raw_df.groupby(["dataset", "method"], as_index=False)["elapsed"]
            .median()
            .rename(columns={"elapsed": "elapsed_median"})
        )
        merged = sum_df.merge(med, on=["dataset", "method"], how="left")
        merged_path = os.path.join(out_dir, "simplecnn_timing_summary.csv")
        merged.to_csv(merged_path, index=False)

        order_map = {m: i for i, m in enumerate(METHOD_ORDER)}
        overall = (
            merged.groupby("method", as_index=False)
            .agg(
                n_datasets=("dataset", "nunique"),
                n_queries=("n_total", "sum"),
                validity=("validity_rate", "mean"),
                norm_dist=("normalized_distance_mean", "mean"),
                sparsity=("sparsity_mean", "mean"),
                composite=("composite_score", "mean"),
                elapsed_mean_s=("elapsed_mean", "mean"),
                elapsed_median_s=("elapsed_median", "mean"),
                total_errors=("n_errors", "sum"),
            )
        )
        best_row = overall.loc[overall["method"] == "codec_best", "elapsed_mean_s"]
        best_t = float(best_row.iloc[0]) if len(best_row) else np.nan
        overall["speedup_codec_best"] = overall["elapsed_mean_s"] / best_t if best_t > 0 else np.nan
        overall["_ord"] = overall["method"].map(order_map).fillna(999)
        overall = overall.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        overall_path = os.path.join(out_dir, "simplecnn_method_overall.csv")
        overall.to_csv(overall_path, index=False)

        disp = overall.copy()
        for c in ["validity", "norm_dist", "sparsity", "composite"]:
            disp[c] = disp[c].map(lambda v: f"{v:.3f}")
        for c in ["elapsed_mean_s", "elapsed_median_s"]:
            disp[c] = disp[c].map(lambda v: f"{v:.4f}")
        disp["speedup_codec_best"] = disp["speedup_codec_best"].map(lambda v: f"{v:.2f}x")
        lines += [
            "## 2. Clean Single-Threaded SimpleCNN CoDec vs. Baselines (seed 13, serialized)",
            "",
            _format_df_table(disp),
            "",
        ]

    # 3. 5-seed DisjointCNN aggregated baselines (already OMP_NUM_THREADS=1)
    disj_runs_path = os.path.join(common.RESULTS_DIR, "combined_baseline_runs_disjointcnn_std_bs32.csv")
    if os.path.exists(disj_runs_path):
        druns = pd.read_csv(disj_runs_path)
        order_map = {m: i for i, m in enumerate(METHOD_ORDER)}
        per_seed = (
            druns.groupby(["method", "seed"], as_index=False)
            .agg(
                validity=("validity_rate", "mean"),
                norm_dist=("normalized_distance_mean", "mean"),
                sparsity=("sparsity_mean", "mean"),
                composite=("composite_score", "mean"),
                elapsed_mean_s=("elapsed_mean", "mean"),
                errors=("n_errors", "sum"),
            )
        )
        dsum = (
            per_seed.groupby("method", as_index=False)
            .agg(
                n_runs=("seed", "nunique"),
                validity=("validity", "mean"),
                validity_std=("validity", "std"),
                norm_dist=("norm_dist", "mean"),
                sparsity=("sparsity", "mean"),
                composite=("composite", "mean"),
                composite_std=("composite", "std"),
                elapsed_mean_s=("elapsed_mean_s", "mean"),
                total_errors=("errors", "sum"),
            )
        )
        best_d = dsum.loc[dsum["method"] == "codec_best", "elapsed_mean_s"]
        best_dt = float(best_d.iloc[0]) if len(best_d) else np.nan
        dsum["speedup_codec_best"] = dsum["elapsed_mean_s"] / best_dt if best_dt > 0 else np.nan
        dsum["_ord"] = dsum["method"].map(order_map).fillna(999)
        dsum = dsum.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
        dsum_path = os.path.join(out_dir, "disjointcnn_method_overall.csv")
        dsum.to_csv(dsum_path, index=False)

        ddisp = dsum.copy()
        ddisp["validity"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(ddisp["validity"], ddisp["validity_std"])]
        ddisp["composite"] = [f"{m:.3f} ± {s:.3f}" for m, s in zip(ddisp["composite"], ddisp["composite_std"])]
        ddisp = ddisp.drop(columns=["validity_std", "composite_std"])
        ddisp["norm_dist"] = ddisp["norm_dist"].map(lambda v: f"{v:.3f}")
        ddisp["sparsity"] = ddisp["sparsity"].map(lambda v: f"{v:.3f}")
        ddisp["elapsed_mean_s"] = ddisp["elapsed_mean_s"].map(lambda v: f"{v:.4f}")
        ddisp["speedup_codec_best"] = ddisp["speedup_codec_best"].map(lambda v: f"{v:.2f}x")
        lines += [
            "## 3. DisjointCNN (std_bs32, 5 seeds x 9 datasets = 45 runs, OMP_NUM_THREADS=1)",
            "",
            _format_df_table(ddisp),
            "",
        ]

    report_path = os.path.join(out_dir, "benchmark_report.md")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved report to {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Clean single-threaded CoDec timing benchmark.")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-dec", type=int, default=30, help="Series per dataset for decomposer micro-benchmark")
    parser.add_argument("--n-samples", type=int, default=50, help="Queries per dataset for SimpleCNN timing")
    parser.add_argument("--only", choices=["decomposers", "simplecnn", "report", "all"], default="all")
    parser.add_argument("--resume", action="store_true", help="Skip already completed SimpleCNN dataset folders")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.only in ("decomposers", "all"):
        run_decomposers(args.out_dir, n_dec=args.n_dec)
    if args.only in ("simplecnn", "all"):
        run_simplecnn(args.out_dir, n_samples=args.n_samples, resume=args.resume)
    if args.only in ("report", "all"):
        build_report(args.out_dir)


if __name__ == "__main__":
    main()
