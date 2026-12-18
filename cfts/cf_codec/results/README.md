# CoDec Main Results Summary

This folder tracks the consolidated benchmark and analysis tables for **CoDec (Counterfactual Decomposition)** in Git. Raw per-query CSVs, per-run folders, and plots reside in [`../experiments/results/`](../experiments/results/) (gitignored).

---

## 1. Datasets, Protocol & Classifiers

**Evaluation protocol** ([`../experiments/common.py`](../experiments/common.py)):
- **5 runs per setting:** seeds `13, 14, 15, 16, 17` (fixing the test query subset and train donor pool; results report **mean ± std** over the 5 seeds).
- **Queries:** up to `250` class-balanced test series per dataset/seed (`72` on Cricket, `205` on Heartbeat), unfiltered for classifier correctness, targeting the classifier's second most likely class.
- **Shared donor pool:** class-balanced subsample of up to `500` training series per seed (`k = 5`, `max_iter = 25` for CoDec).
- **Metrics:** proximity (`normalized_distance`), point `sparsity`, and component count are averaged over **valid counterfactuals only**; `validity_rate` and `elapsed_mean` (seconds/query) cover all queries.

| Dataset | Shape (`C × L`) | Classes | Train / Test | SimpleCNN F1 | TCN F1 | DisjointCNN (`std_bs32`) F1 | MiniRocket F1 | Character |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| `CBF` | `1 × 128` | 3 | 30 / 900 | 0.936 | 0.994 | 0.996 | **0.999** | synthetic shapes |
| `ECG5000` | `1 × 140` | 5 | 500 / 4,500 | 0.625 | **0.634** | 0.598 | 0.583 | heartbeats, 146:1 imbalance |
| `FordA` | `1 × 500` | 2 | 3,601 / 1,320 | 0.935 | 0.956 | **0.977** | 0.945 | engine noise, no trend |
| `Yoga` | `1 × 426` | 2 | 300 / 3,000 | 0.812 | 0.790 | 0.861 | **0.910** | smooth outlines |
| `TwoPatterns` | `1 × 128` | 4 | 1,000 / 4,000 | **1.000** | **1.000** | 0.926 | 0.997 | synthetic steps |
| `FaultDetectionA` | `1 × 5120` | 3 | 10,912 / 2,728 | **1.000** | 0.999 | **1.000** | **1.000** | long, noisy bearing vibration |
| `FruitFlies` | `1 × 5000` | 3 | 17,259 / 17,259 | 0.915 | 0.759 | **0.960** | 0.955 | long, periodic wingbeat sound |
| `Cricket` | `6 × 1197` | 12 | 108 / 72 | 0.943 | 0.878 | **1.000** | 0.986 | 6-channel accelerometer gestures |
| `Heartbeat` | `61 × 405` | 2 | 204 / 205 | 0.643 | 0.602 | **0.757** | 0.699 | 61-channel audio spectrograms |

---

## 2. CoDec vs. Counterfactual Baselines (5-Seed Mean ± Std over 9 Datasets)

Aggregated across all `45` runs (`9` datasets × `5` seeds) per classifier with `0` method errors in DisjointCNN (`disjointcnn_std_bs32`, run with `OMP_NUM_THREADS=1`). Note that SimpleCNN and TCN baseline suites below reflect concurrent 5-seed runs; see [Section 6](#6-clean-single-threaded-timing-benchmark-omp_num_threads1-idle-gpu-1) for contention-free `OMP_NUM_THREADS=1` latencies.

### 2.1 SimpleCNN

| Method | Validity ↑ | Norm. Dist. ↓ | Unchanged Pts ↑ | Time (s/query) ↓ | Composite ↑ |
|:---|---:|---:|---:|---:|---:|
| `comte` | 0.985 ± 0.002 | **0.097 ± 0.000** | **0.757 ± 0.001** | 1.751 ± 0.407 | **0.885 ± 0.001** |
| `native_guide` | **1.000 ± 0.000** | 0.100 ± 0.001 | 0.578 ± 0.002 | 3.657 ± 0.530 | 0.829 ± 0.001 |
| `codec_shapelet` | 0.886 ± 0.002 | 0.127 ± 0.001 | 0.364 ± 0.005 | 0.140 ± 0.035 | 0.713 ± 0.001 |
| `codec_changepoint` | 0.860 ± 0.003 | 0.127 ± 0.001 | 0.361 ± 0.003 | 0.116 ± 0.035 | 0.704 ± 0.001 |
| `codec_best` | 0.904 ± 0.003 | 0.128 ± 0.002 | 0.147 ± 0.001 | 1.013 ± 0.130 | 0.647 ± 0.001 |
| `codec_quantile` | 0.884 ± 0.003 | 0.122 ± 0.001 | 0.147 ± 0.001 | 0.349 ± 0.060 | 0.642 ± 0.001 |
| `codec_eigen` | 0.884 ± 0.003 | 0.108 ± 0.001 | 0.122 ± 0.000 | 28.716 ± 8.895 | 0.637 ± 0.001 |
| `glacier` | 0.998 ± 0.002 | 0.112 ± 0.004 | 0.000 ± 0.000 | 1.042 ± 0.090 | 0.634 ± 0.001 |
| `codec_fourier` | 0.885 ± 0.003 | 0.116 ± 0.001 | 0.110 ± 0.000 | **0.082 ± 0.021** | 0.632 ± 0.001 |
| `codec_stl` | 0.885 ± 0.003 | 0.125 ± 0.001 | 0.116 ± 0.000 | 2.925 ± 0.705 | 0.631 ± 0.001 |
| `codec_emd` | 0.879 ± 0.002 | 0.141 ± 0.001 | 0.132 ± 0.000 | 0.607 ± 0.172 | 0.630 ± 0.001 |
| `codec_wavelet` | 0.874 ± 0.003 | 0.111 ± 0.001 | 0.114 ± 0.000 | 0.111 ± 0.026 | 0.630 ± 0.001 |
| `tsevo` | **1.000 ± 0.000** | 0.230 ± 0.001 | 0.001 ± 0.000 | 3.054 ± 0.323 | 0.606 ± 0.000 |
| `wachter` | 0.877 ± 0.003 | 0.197 ± 0.003 | 0.000 ± 0.000 | 0.658 ± 0.075 | 0.572 ± 0.001 |
| `tscf` | 0.627 ± 0.004 | 0.069 ± 0.002 | 0.000 ± 0.000 | 4.672 ± 0.316 | 0.522 ± 0.001 |

### 2.2 TCN

| Method | Validity ↑ | Norm. Dist. ↓ | Unchanged Pts ↑ | Time (s/query) ↓ | Composite ↑ |
|:---|---:|---:|---:|---:|---:|
| `comte` | 0.995 ± 0.005 | **0.092 ± 0.001** | **0.771 ± 0.002** | 3.784 ± 0.157 | **0.894 ± 0.002** |
| `native_guide` | **1.000 ± 0.000** | 0.094 ± 0.001 | 0.562 ± 0.007 | 14.557 ± 1.213 | 0.826 ± 0.002 |
| `codec_shapelet` | 0.864 ± 0.003 | 0.143 ± 0.001 | 0.281 ± 0.002 | 0.489 ± 0.087 | 0.710 ± 0.002 |
| `codec_changepoint` | 0.838 ± 0.001 | 0.147 ± 0.001 | 0.259 ± 0.005 | 0.328 ± 0.006 | 0.692 ± 0.002 |
| `codec_best` | 0.897 ± 0.009 | 0.121 ± 0.001 | 0.150 ± 0.001 | 1.278 ± 0.587 | 0.647 ± 0.003 |
| `codec_quantile` | 0.856 ± 0.004 | 0.118 ± 0.000 | 0.146 ± 0.002 | 0.767 ± 0.058 | 0.633 ± 0.001 |
| `tscf` | 0.998 ± 0.001 | 0.145 ± 0.003 | 0.000 ± 0.000 | 6.052 ± 0.617 | 0.632 ± 0.000 |
| `codec_eigen` | 0.855 ± 0.004 | 0.103 ± 0.000 | 0.114 ± 0.000 | 50.057 ± 6.273 | 0.626 ± 0.001 |
| `codec_fourier` | 0.861 ± 0.005 | 0.111 ± 0.000 | 0.111 ± 0.000 | **0.221 ± 0.011** | 0.625 ± 0.002 |
| `codec_stl` | 0.856 ± 0.005 | 0.121 ± 0.000 | 0.115 ± 0.000 | 4.574 ± 0.180 | 0.622 ± 0.002 |
| `codec_emd` | 0.854 ± 0.006 | 0.135 ± 0.001 | 0.120 ± 0.000 | 0.944 ± 0.035 | 0.620 ± 0.002 |
| `codec_wavelet` | 0.838 ± 0.005 | 0.105 ± 0.000 | 0.110 ± 0.000 | 0.297 ± 0.023 | 0.618 ± 0.002 |
| `glacier` | 0.938 ± 0.060 | 0.134 ± 0.002 | 0.000 ± 0.000 | 3.740 ± 0.227 | 0.610 ± 0.020 |
| `tsevo` | **1.000 ± 0.000** | 0.238 ± 0.003 | 0.001 ± 0.000 | 12.825 ± 0.537 | 0.605 ± 0.001 |
| `wachter` | 0.939 ± 0.006 | 0.222 ± 0.002 | 0.000 ± 0.000 | 1.314 ± 0.106 | 0.587 ± 0.002 |

### 2.3 DisjointCNN (`std_bs32`, clean `OMP_NUM_THREADS=1`, 45/45 runs, 0 errors)

| Method | Validity ↑ | Norm. Dist. ↓ | Unchanged Pts ↑ | Time (s/query) ↓ | Composite ↑ | Speedup vs. `codec_fourier` |
|:---|---:|---:|---:|---:|---:|---:|
| `comte` | 0.969 ± 0.003 | **0.090 ± 0.001** | **0.745 ± 0.004** | 1.180 ± 0.062 | **0.878 ± 0.002** | 33.8× |
| `native_guide` | **1.000 ± 0.000** | 0.092 ± 0.001 | 0.563 ± 0.007 | 5.118 ± 0.298 | 0.827 ± 0.002 | 146.6× |
| `codec_shapelet` | 0.917 ± 0.001 | 0.123 ± 0.001 | 0.356 ± 0.003 | 0.042 ± 0.002 | 0.723 ± 0.001 | 1.2× |
| `codec_changepoint` | 0.860 ± 0.007 | 0.125 ± 0.001 | 0.341 ± 0.009 | 0.041 ± 0.002 | 0.698 ± 0.003 | 1.2× |
| `codec_quantile` | 0.934 ± 0.001 | 0.120 ± 0.001 | 0.145 ± 0.002 | 0.089 ± 0.002 | 0.659 ± 0.001 | 2.5× |
| `codec_best` | 0.942 ± 0.001 | 0.124 ± 0.000 | 0.134 ± 0.001 | 0.634 ± 0.069 | 0.656 ± 0.000 | 18.2× |
| `codec_stl` | 0.932 ± 0.004 | 0.123 ± 0.001 | 0.124 ± 0.000 | 0.714 ± 0.012 | 0.650 ± 0.001 | 20.5× |
| `codec_fourier` | 0.925 ± 0.003 | 0.117 ± 0.001 | 0.116 ± 0.000 | **0.035 ± 0.002** | 0.647 ± 0.001 | 1.0× |
| `codec_eigen` | 0.908 ± 0.003 | 0.115 ± 0.001 | 0.118 ± 0.000 | 0.056 ± 0.001 | 0.642 ± 0.001 | 1.6× |
| `codec_wavelet` | 0.909 ± 0.003 | 0.114 ± 0.001 | 0.116 ± 0.000 | 0.050 ± 0.002 | 0.642 ± 0.001 | 1.4× |
| `codec_emd` | 0.908 ± 0.003 | 0.138 ± 0.001 | 0.121 ± 0.000 | 0.148 ± 0.003 | 0.638 ± 0.001 | 4.2× |
| `glacier` | **1.000 ± 0.000** | 0.145 ± 0.003 | 0.000 ± 0.000 | 3.003 ± 0.105 | 0.629 ± 0.000 | 86.0× |
| `tscf` | 0.975 ± 0.000 | 0.137 ± 0.002 | 0.000 ± 0.000 | 2.279 ± 0.078 | 0.628 ± 0.000 | 65.3× |
| `tsevo` | **1.000 ± 0.000** | 0.226 ± 0.002 | 0.001 ± 0.000 | 3.017 ± 0.138 | 0.609 ± 0.000 | 86.4× |
| `wachter` | 0.838 ± 0.005 | 0.234 ± 0.002 | 0.000 ± 0.000 | 0.334 ± 0.011 | 0.551 ± 0.002 | 9.6× |

> **Key takeaway:** Gradient-free CoDec variants (`codec_fourier`, `codec_changepoint`, `codec_shapelet`, `codec_wavelet`, `codec_eigen`) run in **19–56 ms/query** on clean single-threaded runs — **10×–228× faster** than gradient/evolutionary baselines (`wachter`, `glacier`, `tsevo`, `tscf`) and **7×–147× faster** than `native_guide` / `comte` on `DisjointCNN` — while matching or beating `wachter`/`tscf`/`glacier`/`tsevo` on validity or proximity. Validity drops on `Heartbeat` (`61` channels) under discrete NUN search at `max_iter = 25` (`<= 2%` SimpleCNN/TCN, `28–51%` DisjointCNN) because only ~25 single-channel swaps can be tested across 61 channels; using attribution-guided ordering or `single_feature` search resolves this (Section 5).

---

## 3. Decomposition Comparison Across 4 Classifiers

Each run compares all 8 exact-sum decompositions on the identical `NUN + Hungarian` stack (`10,135` query-runs per classifier over 9 datasets × 5 seeds).

### 3.1 Macro-Averaged Win Rate & Validity

| Decomposition | SimpleCNN Win Rate (Wins) | TCN Win Rate (Wins) | DisjointCNN Win Rate (Wins) | MiniRocket Win Rate (Wins) |
|:---|---:|---:|---:|---:|
| `eigen` | **0.228** (4.0/8) | **0.252** (4.6/8) | **0.165** (2.6/9) | **0.251** (4.2/8) |
| `shapelet` | 0.150 (2.2/8) | 0.096 (0.4/8) | 0.121 (1.2/9) | 0.159 (2.0/8) |
| `wavelet` | 0.150 (0.0/8) | 0.170 (0.6/8) | 0.129 (0.8/9) | 0.153 (0.6/8) |
| `changepoint` | 0.101 (0.8/8) | 0.060 (0.6/8) | 0.158 (**2.8/9**) | 0.107 (1.2/8) |
| `quantile` | 0.068 (0.0/8) | 0.074 (0.2/8) | 0.126 (0.4/9) | 0.066 (0.0/8) |
| `fourier` | 0.094 (0.0/8) | 0.122 (0.4/8) | 0.109 (0.2/9) | 0.072 (0.0/8) |
| `emd` | 0.064 (1.0/8) | 0.077 (1.2/8) | 0.090 (1.0/9) | 0.056 (0.0/8) |
| `stl` | 0.035 (0.0/8) | 0.031 (0.0/8) | 0.068 (0.0/9) | 0.057 (0.0/8) |

### 3.2 Winning Decomposition per Dataset

| Dataset | SimpleCNN | TCN | DisjointCNN (`std_bs32`) | MiniRocket |
|:---|:---|:---|:---|:---|
| `CBF` | `eigen` (0.40) | `eigen` (0.44) | `changepoint` (0.17) | `eigen` (0.32) |
| `ECG5000` | `changepoint` (0.22) | `wavelet` (0.16) | `eigen` (0.19) | `wavelet` (0.19) |
| `FordA` | `eigen` (0.35) | `eigen` (0.34) | `eigen` (0.26) | `eigen` (0.35) |
| `Yoga` | `eigen` (0.34) | `eigen` (0.37) | `changepoint` (0.41) | `eigen` (0.34) |
| `TwoPatterns` | `eigen` (0.48) | `eigen` (0.46) | `eigen` (0.28) | `eigen` (0.53) |
| `FaultDetectionA` | `shapelet` (0.50) | `eigen` (0.32) | `wavelet` (0.27) | `shapelet` (0.40) |
| `FruitFlies` | `shapelet` (0.31) | `changepoint` (0.20) | `shapelet` (0.24) | `changepoint` (0.25) |
| `Cricket` | `emd` (0.28) | `emd` (0.24) | `emd` (0.24) | `shapelet` (0.29) |
| `Heartbeat` | *excluded (<20% val.)* | *excluded (<20% val.)* | `changepoint` (0.17) | *excluded (<20% val.)* |

---

## 4. Meta-Selector (Leave-One-Dataset-Out, 4 Classifiers / 33 Tasks)

Strict Leave-One-Dataset-Out (LODO) evaluation across the `33` informative `(dataset, classifier)` tasks (`meta_selector/lodo_benchmark.csv`):

| Selector Strategy | Mean Utility ↑ | Utility Regret ↓ | Mean Win Rate ↑ | Win-Rate Gap Closed | Mean Norm. Dist. ↓ | Mean Validity ↑ | Top-1 Hit Rate ↑ | Top-2 Hit Rate ↑ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **SBS (`always eigen`)** | **0.8476** | **0.0132** | 0.2435 | 0.0% | 0.1181 | 0.9636 | 0.485 | 0.576 |
| `ExtraTrees(d=3) [core]` | 0.8471 | 0.0138 | 0.2316 | -17.3% | 0.1193 | **0.9644** | 0.515 | 0.606 |
| `Ridge(a=10) [core]` | 0.8434 | 0.0174 | **0.2539** | **+15.3%** | **0.1170** | 0.9585 | **0.545** | **0.667** |
| `kNN(k=6) [core]` | 0.8246 | 0.0362 | 0.2307 | -18.7% | 0.1190 | 0.9398 | 0.485 | 0.545 |
| `Oracle (by win_rate)` | 0.8387 | 0.0221 | 0.3119 | 100.0% | 0.1156 | 0.9512 | 1.000 | 1.000 |
| `Oracle (by utility)` | 0.8608 | 0.0000 | 0.2688 | +37.1% | 0.1160 | 0.9758 | 0.515 | 0.818 |

> **Key takeaway:** Because `eigen` (SSA) is already a strong default (`0.8476` utility, `0.9636` validity), fixed-dataset-count LODO predictors face an unavoidable ceiling on utility regret; however, `Ridge` closes **+15.3%** of the win-rate gap over always picking `eigen` and achieves the highest top-1 (`54.5%`) and top-2 (`66.7%`) dataset-winner accuracy.

---

## 5. Attribution-Guided Component Ordering & Changed Components

Evaluated over all `27` `(dataset × classifier)` combinations (`9` datasets × `SimpleCNN`, `TCN`, `DisjointCNN`), comparing CoDec's default cost ordering (`cost`) against component-wise `occlusion`, path-integrated gradients (`ig`), and proximity-normalized IG (`ig_eff` = $A_{\text{IG}}(s) / \|\Delta_s\|_2$):

| Ordering | Tasks | Validity ↑ | Norm. Dist. ↓ | Components Changed ↓ | Channels Changed ↓ | Unchanged Pts ↑ | Search Steps ↓ |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `cost` (default) | 27 | 0.880 | 0.121 | 4.75 | 2.48 | 0.175 | 5.30 |
| **`ig`** | 27 | **0.959** | 0.113 | **2.16** | 1.37 | **0.259** | **3.22** |
| `occlusion` | 27 | 0.955 | 0.112 | **2.16** | **1.35** | **0.259** | 3.25 |
| `ig_eff` | 27 | 0.939 | **0.109** | 2.66 | 1.87 | 0.249 | 3.90 |

By classifier, `ig` improves validity over `cost` from **0.880 → 0.944** (`SimpleCNN`), **0.852 → 0.951** (`TCN`), and **0.910 → 0.981** (`DisjointCNN`), driven largely by `Heartbeat` (`61` channels: `0.014 → 0.557` on `SimpleCNN`, `0.012 → 0.810` on `TCN`, `0.437 → 0.960` on `DisjointCNN`) while more than halving components changed (**4.75 → 2.16**).

**Most frequently changed components** (`cost` vs. `ig`, averaged across 27 tasks in `attribution_pilot_component_changes.csv`):
- `eigen`: `cost` changes `mode_1` (`0.951`), `mode_2` (`0.615`), `mode_3` (`0.538`); `ig` focuses on `mode_1` (`0.610`) and `residual` (`0.488`).
- `fourier`: `cost` starts with `band_1_low` (`0.979`) and `band_2` (`0.784`); `ig` balances `band_1_low` (`0.468`), `band_2` (`0.445`), and `band_4_high` (`0.407`).
- `wavelet`: both prioritize `approx` (`cost`: `0.962`, `ig`: `0.693`), while `ig` pairs it with high-frequency details `d1` (`0.339`) instead of `d9`/`d8`.
- `quantile` / `stl`: `trend` stays the primary carrier (`0.940`/`0.805` `cost`, `0.726`/`0.631` `ig`), followed by `spikes`/`seasonal`.
- `shapelet` / `changepoint`: `ig` halves redundant edits (`window_1` `0.804` → `remainder` `0.647`; `seg_1` `0.819 → 0.459`).

---

## 6. Clean Single-Threaded Timing Benchmark (`OMP_NUM_THREADS=1`, Idle GPU 1)

Executed strictly serialized (1 process at a time, zero CPU/GPU contention) under `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` via [`../experiments/benchmark_timing.py`](../experiments/benchmark_timing.py).

### 6.1 Decomposer Micro-Benchmark (mean ms / full series, `n = 30`, exact-sum error)

| Decomposer | CBF (`1×128`) | ECG5000 (`1×140`) | FordA (`1×500`) | Yoga (`1×426`) | TwoPatterns (`1×128`) | FaultDet.A (`1×5120`) | FruitFlies (`1×5000`) | Cricket (`6×1197`) | Heartbeat (`61×405`) | Macro Mean (ms) | Max Recon Err |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fourier` | 0.300 | 0.145 | 0.157 | 0.178 | 0.140 | 0.376 | 0.335 | 1.057 | 7.814 | **1.167** | `1.91e-06` |
| `changepoint` | 0.251 | 0.282 | **0.138** | 0.339 | 0.301 | **0.103** | 0.446 | 1.916 | 10.491 | **1.585** | `0` |
| `wavelet` | 0.421 | 0.196 | 0.369 | 0.294 | 0.187 | 1.244 | 1.057 | 2.732 | 14.195 | **2.300** | `1.91e-06` |
| `shapelet` | **0.106** | **0.103** | 0.261 | **0.180** | **0.108** | 6.449 | 6.801 | 3.643 | 9.698 | **3.039** | `0` |
| `eigen` | 0.390 | 0.408 | 1.277 | 1.058 | 0.366 | 9.370 | 9.004 | 12.991 | 53.013 | **9.764** | `1.91e-06` |
| `quantile` | 0.503 | 0.523 | 1.553 | 1.185 | 0.484 | 81.471 | 73.940 | 26.335 | 70.540 | **28.504** | `1.91e-06` |
| `emd` | 4.752 | 3.778 | 3.681 | 5.775 | 3.799 | 25.950 | 26.671 | 67.910 | 318.145 | **51.162** | `1.91e-06` |
| `stl` | 5.641 | 4.475 | 88.593 | 13.019 | 4.514 | 114.274 | 736.076 | 177.886 | 2381.890 | **391.819** | `1.91e-06` |

### 6.2 End-to-End Serialized SimpleCNN Timing (Seed 13, 330 Queries/Method, 0 Errors)

Run with `n = 50` on the 5 univariate short/medium datasets (`CBF`, `ECG5000`, `FordA`, `Yoga`, `TwoPatterns`) and `n = 20` on the 4 long/multivariate datasets (`FaultDetectionA`, `FruitFlies`, `Cricket`, `Heartbeat`):

| Method | Validity ↑ | Norm. Dist. ↓ | Unchanged Pts ↑ | Composite ↑ | Mean (s/query) ↓ | Median (s/query) ↓ | Speedup (`codec_fourier` = 1×) |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `codec_changepoint` | 0.881 | 0.126 | 0.369 | 0.714 | **0.0192** | **0.0183** | 1.00× |
| `codec_fourier` | 0.890 | 0.113 | 0.126 | 0.639 | **0.0193** | 0.0185 | 1.00× |
| `codec_shapelet` | 0.890 | 0.126 | 0.363 | 0.715 | 0.0256 | 0.0246 | 1.3× |
| `codec_wavelet` | 0.879 | 0.109 | 0.136 | 0.640 | 0.0333 | 0.0251 | 1.7× |
| `codec_eigen` | 0.890 | 0.105 | 0.141 | 0.646 | 0.0392 | 0.0372 | 2.0× |
| `codec_quantile` | 0.890 | 0.121 | 0.159 | 0.648 | 0.0833 | 0.0822 | 4.3× |
| `comte` | 0.996 | 0.097 | **0.755** | **0.888** | 0.1253 | 0.1217 | 6.5× |
| `codec_emd` | 0.879 | 0.141 | 0.127 | 0.629 | 0.1410 | 0.1384 | 7.3× |
| `codec_best` | 0.912 | 0.125 | 0.149 | 0.651 | 0.2815 | 0.3159 | 14.6× (due to STL) |
| `native_guide` | **1.000** | 0.095 | 0.602 | 0.839 | 0.4960 | 0.4358 | 25.7× |
| `codec_stl` | 0.890 | 0.123 | 0.148 | 0.644 | 0.7166 | 0.7324 | 37.2× |
| `wachter` | 0.854 | 0.189 | 0.000 | 0.566 | 0.7934 | 0.2364 | 41.2× |
| `tsevo` | **1.000** | 0.229 | 0.001 | 0.606 | 0.9132 | 0.9101 | 47.4× |
| `glacier` | **1.000** | 0.112 | 0.000 | 0.635 | 1.0142 | 1.0028 | 52.6× |
| `tscf` | 0.650 | **0.076** | 0.000 | 0.528 | 4.3824 | 4.6050 | 227.4× |

---

## 7. Reproducing These Summaries

From `cfts/cf_codec/experiments/` using the project virtual environment:

```bash
# 5-seed ablation + baseline cross-dataset summaries (example: SimpleCNN, DisjointCNN)
OMP_NUM_THREADS=1 python analyze.py --model-tag simplecnn
OMP_NUM_THREADS=1 python analyze.py --model-tag disjointcnn_std_bs32

# Meta-selector LODO evaluation (4 classifiers, 33 tasks)
python evaluate_meta_selector.py

# Attribution-guided ordering pilot (example: FordA on TCN)
python attribution_pilot.py --dataset FordA --model tcn --n-samples 250

# Clean single-threaded timing benchmark (all 8 decomposers + SimpleCNN serialized on idle GPU 1)
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  python benchmark_timing.py
```
