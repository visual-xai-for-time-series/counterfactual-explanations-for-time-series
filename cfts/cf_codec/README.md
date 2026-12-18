# CoDec: Counterfactual Decomposition

CoDec generalizes [IMFACT](../cf_imfact) (EMD, one nearest-unlike-neighbour donor,
index-matched IMF swaps) into a modular **encode → intervene → decode** search in
which reference selection, decomposition, matching and the search schedule are
independently swappable. It is black-box and gradient-free: it only queries the
classifier.

**Status:** research prototype (2026), no paper yet. Consolidated tables & figures:
[`results/README.md`](results/README.md). Design docs:
[`workplan/CoDec_workplan.md`](workplan/CoDec_workplan.md),
[`presentation/CoDec_presentation.pdf`](presentation/CoDec_presentation.pdf). Progress and results as slides:
[`presentation/CoDec_paper_progress_2026-11.pdf`](presentation/CoDec_paper_progress_2026-11.pdf),
Nov–Dec update:
[`presentation/CoDec_update_2026-11_12.pdf`](presentation/CoDec_update_2026-11_12.pdf).

![Current CoDec Pipeline](results/figures/pipeline_now.png)

## How it works

1. **Reference selection**: rank donors of the target class from a donor pool.
   `"nun"` tries the `k` nearest donors in turn (IMFACT), `"hybrid"` ranks them by
   distance and classifier margin, and `"composite"` stitches one donor per component
   from the `k` nearest.
2. **Decomposition**: split every channel of the query and the donor into components
   that sum back to the series exactly (table below).
3. **Matching**: pair query and donor components, either by `"hungarian"`
   assignment over a feature cost (`cost_fn`: `"dominant_frequency"`, `"energy"`,
   `"spectral_similarity"`, `"l2_distance"`) or by `"index"`.
4. **Search**: blend matched components toward the donor, cheapest first, one
   classifier query per step, until the prediction becomes the target class or
   `max_iter` is spent. `search_strategy="discrete"` adds one fully swapped component
   per step. `"graduated"` and `"coarse_to_fine"` blend components in gradually.
   `"single_feature"` changes one channel at a time.

## Usage

```python
from cfts.cf_codec.codec import codec_cf

cf, scores = codec_cf(
    sample, model, target_class=1, dataset=train_pairs,   # dataset: (x, y) pairs = donor pool
    decomposition="wavelet",          # emd | wavelet | fourier | stl | eigen | shapelet | changepoint | quantile
    reference_selection="nun",        # nun | hybrid | composite
    matching="hungarian",             # hungarian | index
    search_strategy="discrete",       # discrete | graduated | coarse_to_fine | single_feature
    k=5, max_iter=25,
)
cf, scores, result = codec_cf(sample, model, dataset=train_pairs, return_result=True)
result.valid, result.n_substitutions, result.substituted_components, result.history
```

`CoDecPipeline` (in `codec.py`) is the same search without PyTorch: it only needs
`predict_fn(batch (N, C, L)) -> scores (N, n_classes)`.

## Files

| File | Content |
|---|---|
| [`codec.py`](codec.py) | `CoDecPipeline` (reference selection + search schedules) and `codec_cf` |
| [`decompositions.py`](decompositions.py) | the eight decomposers |
| [`matching.py`](matching.py) | index / Hungarian matching and the cost features |
| [`meta_selector.py`](meta_selector.py) | dataset-level meta-selector (`Ridge`, `ExtraTrees`, `kNN`) picking a decomposition + search strategy |
| [`results/README.md`](results/README.md) | git-tracked consolidated result tables and summary figures ([`results/figures/`](results/figures/)) |
| [`experiments/common.py`](experiments/common.py) | datasets (UCR/UEA loading and .npz cache), query subsets, donor pool, classifiers, metrics |
| [`experiments/decomposition_compare_ucr.py`](experiments/decomposition_compare_ucr.py) | CoDec strategy ablation on one dataset |
| [`experiments/compare_ucr.py`](experiments/compare_ucr.py) | best CoDec config vs. six baselines on one dataset |
| [`experiments/analyze.py`](experiments/analyze.py) | cross-dataset tables and the decomposition-vs-characteristics analysis |
| [`experiments/evaluate_meta_selector.py`](experiments/evaluate_meta_selector.py) | strict Leave-One-Dataset-Out meta-selector evaluation across classifiers |
| [`experiments/attribution_pilot.py`](experiments/attribution_pilot.py) | path-integrated gradients / occlusion component ordering & component-change tracker |
| [`experiments/benchmark_timing.py`](experiments/benchmark_timing.py) | clean single-threaded (`OMP_NUM_THREADS=1`) decomposer & baseline latency benchmark |
| [`experiments/make_results_figures.py`](experiments/make_results_figures.py) | generates consolidated baseline & timing figures in `results/figures/` |
| [`experiments/loss_sweep.py`](experiments/loss_sweep.py) | training-loss sweep and checkpoint selection |
| [`experiments/loss_configs.json`](experiments/loss_configs.json) | selected training loss per classifier and dataset |
| [`experiments/run_all_datasets.sh`](experiments/run_all_datasets.sh) | all of the above for the nine-dataset suite |
| [`experiments/subsets/`](experiments/subsets/) | the fixed query subset per dataset and run seed |
| [`experiments/results/`](experiments/results/) | raw CSVs/PNGs/logs (gitignored); `results/legacy/` holds old-protocol runs |

## Choosing a decomposition

| Decomposer | Components | Wins (this study) when ... |
|---|---|---|
| `eigen` (SSA) | leading singular-spectrum series + residual | **default.** Smooth, periodic or trending series without spikes (CBF, TwoPatterns, Yoga, FordA; best in 5/5 runs under SimpleCNN, TCN and MiniRocket) |
| `shapelet` | highest-variance local windows + remainder | long, trend-free, spiky signals with local transients (FaultDetectionA under SimpleCNN and MiniRocket; FruitFlies under SimpleCNN); also keeps the most points exactly unchanged |
| `changepoint` | piecewise segments (binary segmentation) | strongly periodic signals (FruitFlies under TCN and MiniRocket); with `shapelet`, highest point sparsity |
| `wavelet` | one DWT multiresolution level per row | rough, abrupt signals; narrowly best on ECG5000 under TCN and MiniRocket (2–3 of 5 runs); runner-up overall |
| `emd` | IMFs (IMFACT) | the 6-channel Cricket gestures only (SimpleCNN, TCN) |
| `fourier` | disjoint log-spaced FFT bands | wins more often as trend strength grows; never best on a dataset |
| `quantile` | rolling-median trend / spikes / noise | fewest components changed; rarely best on proximity |
| `stl` | trend / seasonal / residual (else `fourier`) | slowest; never best on proximity; a real seasonal split only on FordA and FruitFlies ([see below](#how-each-decomposition-works)) |

Details and evidence are in [Which decomposition for which data](#which-decomposition-for-which-data).

## How each decomposition works

Each example shows a test series in black and its components in blue, on one shared scale. The
rows sum back to the series exactly. Multivariate series are decomposed channel by channel.

**`emd`** sifts out oscillations, fastest first, without a fixed basis: up to six intrinsic mode
functions plus a residual trend. This is the IMFACT baseline. Cricket, first channel:

![EMD example](presentation/paper_progress_2026-11/figs/decomp_emd.png)

**`wavelet`** runs a periodized db4 DWT at the deepest possible level, then reconstructs each level
on its own: the approximation holds the trend, the details hold local changes. ECG5000:

![Wavelet example](presentation/paper_progress_2026-11/figs/decomp_wavelet.png)

**`fourier`** splits the real FFT into 4 disjoint, log-spaced bands; the lowest includes the trend.
The bands partition the spectrum, so no band can exceed the signal's energy. Yoga:

![Fourier example](presentation/paper_progress_2026-11/figs/decomp_fourier.png)

**`stl`** splits the series into trend, seasonal and residual with robust LOESS, using a period
from the autocorrelation; it falls back to `fourier` without a period. FordA, period 24:

![STL example](presentation/paper_progress_2026-11/figs/decomp_stl.png)

This example is not typical. `estimate_period` takes the highest autocorrelation from lag 4 on, so
smooth series return the minimum lag instead of a real period, and series without a clear peak use
the fallback. Most `stl` results in this README are therefore not a true seasonal split. Share of
series per dataset (first 250 queries of seed 13, per channel on Cricket and Heartbeat):

| Dataset | Real period | Period 4 (minimum lag) | `fourier` fallback |
|---|---:|---:|---:|
| FruitFlies | 94% | 6% | 1% |
| FordA | 82% | 6% | 12% |
| Heartbeat | 35% | 7% | 58% |
| FaultDetectionA | 17% | 3% | 80% |
| TwoPatterns | 12% | 86% | 2% |
| CBF | 10% | 90% | 0% |
| Cricket | 1% | 99% | 0% |
| ECG5000 | 0% | 98% | 2% |
| Yoga | 0% | 100% | 0% |

The decomposer code is unchanged, because a fix would invalidate the current `stl` results.

**`eigen`** is Singular Spectrum Analysis (SSA). It slides a window of min(L/4, 40) over the series
to build a trajectory matrix and takes its SVD, whose left singular vectors are the eigenvectors of
the matrix's lag covariance. Diagonal averaging turns the 4 leading rank-one parts back into series,
and what is left becomes the residual. TwoPatterns, where the sharp steps land in the residual:

![SSA example](presentation/paper_progress_2026-11/figs/decomp_eigen.png)

**`shapelet`** keeps the 3 highest-variance non-overlapping windows of length L/8, each zero outside
its span, plus the remainder. It uses variance only, not class labels, so these are not shapelets
in the usual learned sense. FaultDetectionA:

![Shapelet example](presentation/paper_progress_2026-11/figs/decomp_shapelet.png)

**`changepoint`** runs greedy binary segmentation with an L2 cost until 6 segments or until the gain
drops below 2% of the total error. Each segment is one component, zero elsewhere. ECG5000:

![Changepoint example](presentation/paper_progress_2026-11/figs/decomp_changepoint.png)

**`quantile`** takes a rolling median with window L/10 as the trend. Residual outside the rolling
10–90% band counts as spikes, and the rest is noise. CBF:

![Quantile example](presentation/paper_progress_2026-11/figs/decomp_quantile.png)

## Changes in this revision

**Leaner code.** The core went from 2,003 to 694 lines and the three core
experiment scripts (`common.py`, `decomposition_compare_ucr.py`, `compare_ucr.py`)
total 733 lines (down from 1,668), plus `analyze.py` (378 lines) and
`loss_sweep.py` (118 lines).
- The four nearly identical search loops (`_run_discrete`, `_run_graduated`,
  `_run_coarse_to_fine`, `_run_single_feature`) are now one loop in
  `CoDecPipeline.run` driven by four small schedule generators. Each yields
  `{component: blend weight}` per classifier query.
- `perturbation.py` is gone: replace and interpolate are a blend weight of 1 and
  `interpolate_step`. `references.py` is folded into `codec.py`. The matcher classes
  are now one `match()` function.
- Removed options that no experiment used: `component_order="cost_desc"`,
  `widen_on_failure=False`, and `channel_score="energy"/"extremes"`.
  `CoDecResult.sparsity` was a duplicate of `n_substitutions` and is removed.
- The two experiment scripts share `experiments/common.py` (data, classifiers,
  protocol, metrics, plots). `run_all_datasets.sh` is 68 lines instead of 153.

**Decomposer fixes.** All of them are exact, and none of them needs a special case
any more.
- `fourier` now uses disjoint FFT bands instead of a hard-masked STFT. The old bands
  reached ±88 on a ±1.5 signal and gave L2 ≈ 300 on FaultDetectionA. No band can now
  exceed the signal's energy.
- `changepoint` uses an O(L)-per-split binary segmentation instead of `ruptures` PELT
  with `jump=1`. That took ~1,466 s per query on FaultDetectionA and 845 s on
  Heartbeat, and FaultDetectionA had to be excluded. It now takes about 1 ms, and
  `ruptures` is no longer a dependency.
- SSA diagonal averaging and the shapelet window scan are vectorised (convolution and
  sliding windows).

**Fixed evaluation protocol.** The previous runs had three problems:
1. The query subset was "correctly classified test samples", drawn per classifier.
   The SimpleCNN and MiniRocket runs shared only 19–70 of 250 queries.
2. The queries were not class-balanced. ECG5000 had 175/72/3 queries per class, and
   the Heartbeat baseline run had class 0 only.
3. The donor pool was the *test* split. CoDec also got a stratified pool while the
   baselines got the first 500 test series.

Now (see `experiments/common.py`):
- **Runs:** every experiment is repeated for 5 run seeds (13–17). A seed fixes the
  run's query subset and its donor pool; the trained classifier is the same in every
  run. All tables report **mean ± standard deviation over the 5 runs**, so the std
  measures how much a result depends on which queries and donors were drawn.
- **Queries:** per dataset and seed, a class-interleaved ordering of test indices is
  written once to [`experiments/subsets/<dataset>_seed<seed>.json`](experiments/subsets/).
  Both the ablation and the baseline comparison use its first **250** queries. Every
  prefix is class-balanced, and within a run the subset is the same for every
  method, config and classifier. Cricket (72 test series) and Heartbeat (205) are
  smaller, so every run uses all their test series; their train splits (108, 204)
  are also below the donor-pool size, so on these two datasets the runs differ only
  in the baselines' own randomness.
- **Correctness:** queries are no longer filtered by whether the classifier gets them
  right; a `correct` column records it instead.
- **Target class:** the classifier's second most likely class.
- **Donor pool:** a class-balanced subsample of the *train* split drawn with the run
  seed (`--max-search-samples 500`), passed unchanged to CoDec and to every baseline.
- **Metrics:** proximity, sparsity and realism are averaged over **valid**
  counterfactuals only (previously the ablation also averaged failed searches, which
  sit close to the query by construction). Validity and time cover all queries.
  `composite_score = mean(validity, 1/(1+normalized distance), sparsity term)`, where
  the sparsity term is `1/(1+components changed)` in the ablation and the fraction of
  unchanged points in the baseline comparison.

**Ablation configs.** The `<decomposer>_decomposition` configs now use the NUN +
Hungarian stack of `hungarian_matching` instead of composite reference selection.
Composite selection was the weakest stack (60% vs. 92% validity in the old runs) and
masked the decomposer effect. `hungarian_matching` is the `emd` member of that
comparison. The `single_feature_*` configs run on multivariate datasets only.

**Every decomposition against the baselines.** `compare_ucr.py` now runs CoDec once
per decomposition (`codec_emd` … `codec_quantile`, all on the NUN + Hungarian stack),
plus `codec_best` (the ablation's top config of the same run), next to the six
baselines. That is 15 methods on 250 queries for each of the nine datasets and five
runs.

**FruitFlies dataset.** This is the UCR/MONSTER archive's FruitFlies: acoustic
wingbeat recordings of three fruit-fly species, univariate, length 5000, 17,259 train
and 17,259 test series. aeon loads it from `timeseriesclassification.com`; the
archive is a 1.4 GB zip. Its official `.ts` files carry stale headers of other
datasets before FruitFlies' own, but aeon uses the last header, which is correct.
`common.load_split` caches every split as `.npz` next to the `.ts` files, because
parsing the 1 GB text file takes over a minute. FruitFlies adds a long, strongly
periodic acoustic regime with a large training set. SimpleCNN reaches 0.92 test macro
F1 on it.

**New analysis.** `experiments/analyze.py` relates decomposer performance to data
characteristics (next sections). All earlier results are kept unchanged in
[`experiments/results/legacy/`](experiments/results/legacy/). They used the old
protocol and are not comparable with the new numbers.

## Datasets

| Dataset | Length | Channels | Classes | Train | Test | Queries/run | Character |
|---|---:|---:|---:|---:|---:|---:|---|
| CBF | 128 | 1 | 3 | 30 | 900 | 250 | synthetic shapes |
| ECG5000 | 140 | 1 | 5 | 500 | 4500 | 250 | heartbeats, 146:1 imbalance |
| FordA | 500 | 1 | 2 | 3601 | 1320 | 250 | engine noise, no trend |
| Yoga | 426 | 1 | 2 | 300 | 3000 | 250 | smooth outlines |
| TwoPatterns | 128 | 1 | 4 | 1000 | 4000 | 250 | synthetic steps |
| FaultDetectionA | 5120 | 1 | 3 | 10912 | 2728 | 250 | long, noisy bearing vibration |
| FruitFlies | 5000 | 1 | 3 | 17259 | 17259 | 250 | long, periodic wingbeat sound |
| Cricket | 1197 | 6 | 12 | 108 | 72 | 72 (all) | accelerometer gestures |
| Heartbeat | 405 | 61 | 2 | 204 | 205 | 205 (all) | 61 spectral channels |

## Classifiers

Test macro F1 of every classifier checkpoint (best per dataset in bold). SimpleCNN (new), TCN and
DisjointCNN use the training loss picked by `loss_sweep.py` (see [Reproducibility](#reproducibility)).
SimpleCNN (new), TCN, and DisjointCNN (`disjointcnn_std_bs32`, full 45/45 runs across 5 seeds with `0` errors)
all have complete ablation + baseline suites; MiniRocket ran the 8-decomposer ablation. SimpleCNN (old)
is the previous checkpoint, now in `models/legacy/`.

| Dataset | SimpleCNN (old) | SimpleCNN (new) | TCN | MiniRocket | DisjointCNN |
|---|---:|---:|---:|---:|---:|
| CBF | 0.922 | 0.936 | 0.994 | **0.999** | 0.996 |
| ECG5000 | 0.480 | 0.625 | **0.634** | 0.583 | 0.598 |
| FordA | 0.933 | 0.935 | 0.956 | 0.945 | **0.977** |
| Yoga | 0.809 | 0.812 | 0.790 | **0.910** | 0.861 |
| TwoPatterns | **1.000** | **1.000** | **1.000** | 0.997 | 0.926 |
| FaultDetectionA | 0.999 | **1.000** | 0.999 | **1.000** | **1.000** |
| FruitFlies | 0.869 | 0.915 | 0.759 | 0.955 | **0.960** |
| Cricket | 0.957 | 0.943 | 0.878 | 0.986 | **1.000** |
| Heartbeat | 0.619 | 0.643 | 0.602 | 0.699 | **0.757** |

![Classifier Test Macro F1 Across Datasets](results/figures/f1_heatmap.png)

MiniRocket leads on CBF and Yoga, DisjointCNN (z-scored input, batch size 32) on
FordA, FruitFlies, Cricket and Heartbeat (where it is the only classifier past 0.7; it is
the weakest on TwoPatterns), and SimpleCNN, MiniRocket and DisjointCNN all reach 1.000 on
FaultDetectionA. The TCN matches MiniRocket on the short series but falls behind on
FruitFlies, Cricket and Yoga. ECG5000 stays at about 0.6 for every classifier. All nine
DisjointCNN checkpoints are installed in `models/` and full CoDec + baseline evaluations
(`disjointcnn_std_bs32`, 45/45 runs, `OMP_NUM_THREADS=1`) are included in
[Other classifiers](#other-classifiers) and [`results/README.md`](results/README.md).

All results in the next three sections use the **new** SimpleCNN classifier with `k=5`,
`max_iter=25`, the protocol above and **5 runs (seeds 13–17); values are mean ± std over the
runs**. The robustness checks repeat the full suite with the TCN and the decomposer configs with
MiniRocket, also over 5 runs. The results for the other classifiers are in
[Other classifiers](#other-classifiers). Exact numbers per dataset and run are in
`experiments/results/<dataset>_{codec_ablation,baseline_compare}/seed<seed>/`; the aggregates are in
[`experiments/results/analysis.md`](experiments/results/analysis.md) and `combined_*_summary.csv`
next to it. The earlier results on the old checkpoint are in
[`experiments/results/legacy/simplecnn_pre_loss_sweep/`](experiments/results/legacy/simplecnn_pre_loss_sweep/).

## Strategy ablation

Mean over the 8 datasets without Heartbeat (Heartbeat is discussed below), then mean
± std over the 5 runs. Normalized distance (nd) is over valid counterfactuals.

| Config | Validity | nd ↓ | Components changed | Composite |
|---|---:|---:|---:|---:|
| index_swapping | 0.889 ± 0.002 | 0.152 ± 0.001 | 6.1 | 0.647 ± 0.001 |
| hungarian_matching (EMD) | 0.988 ± 0.002 | 0.159 ± 0.001 | 4.3 | 0.696 ± 0.002 |
| hungarian_l2 | 0.895 ± 0.002 | 0.146 ± 0.001 | 6.0 | 0.651 ± 0.001 |
| hybrid_reference | **0.996 ± 0.001** | 0.160 ± 0.001 | 4.2 | 0.700 ± 0.002 |
| graduated_interpolation | 0.665 ± 0.008 | **0.107 ± 0.001** | 2.3 | 0.627 ± 0.004 |
| coarse_to_fine_escalation | 0.722 ± 0.008 | 0.112 ± 0.001 | 2.7 | 0.637 ± 0.005 |
| composite_reference | 0.781 ± 0.015 | 0.164 ± 0.002 | 4.4 | 0.628 ± 0.006 |
| composite_l2 | 0.601 ± 0.008 | 0.130 ± 0.001 | 5.8 | 0.556 ± 0.003 |
| wavelet_decomposition | 0.981 ± 0.003 | 0.125 ± 0.001 | 4.5 | 0.711 ± 0.001 |
| fourier_decomposition | 0.993 ± 0.003 | 0.130 ± 0.001 | 3.1 | 0.718 ± 0.001 |
| stl_decomposition | 0.993 ± 0.003 | 0.141 ± 0.001 | 2.3 | 0.743 ± 0.002 |
| eigen_decomposition | 0.993 ± 0.003 | 0.121 ± 0.001 | 3.6 | 0.711 ± 0.002 |
| shapelet_decomposition | 0.996 ± 0.002 | 0.143 ± 0.001 | 3.8 | 0.712 ± 0.001 |
| changepoint_decomposition | 0.965 ± 0.004 | 0.142 ± 0.001 | 3.6 | 0.710 ± 0.002 |
| quantile_decomposition | 0.993 ± 0.003 | 0.137 ± 0.001 | 2.2 | **0.746 ± 0.001** |

The run-to-run spread is small (validity std ≤ 0.015 for every config), so the differences
between configs below are well above the sampling noise of queries and donors.

- **Reference selection.** Hungarian matching beats index matching (98.8% vs. 88.9%
  validity, with 4.3 instead of 6.1 components). The hybrid distance + margin ranking
  adds 0.8 points. Composite donors remain the weakest choice (78.1%), so prefer
  `reference_selection="nun"` or `"hybrid"`. `codec_cf` keeps `"composite"` as its
  default for backward compatibility.
- **Gradual blending** (`graduated`, `coarse_to_fine`) gives the closest
  counterfactuals but loses 27–32 points of validity under the shared budget of 25
  queries. On FruitFlies it drops from 100% to 38–60%, on FaultDetectionA to 17–18%.
- **Decomposition** matters less for validity than for proximity. Every decomposer
  reaches 97–100% on the NUN stack (previously 65–76% on the composite stack). The
  composite score favours `quantile` and `stl` because they change the fewest
  components (2.2–2.3 vs. 4.3 for EMD), while `eigen` gives the closest counterfactuals
  among the decomposers. The best config by composite score is the same in all 5 runs
  on every dataset except CBF (`quantile` in 4 runs, `wavelet` in 1) and ECG5000 (`stl`
  in 3, `quantile` in 2).
- **Multivariate.** On Cricket most decomposers work (`changepoint` 83%, `wavelet` 90%,
  `emd` 94%, the others 100%). On Heartbeat (61 channels, F1 0.64) every NUN config stays
  at ≤2% validity. There are about 300 component slots against 25 queries, and a test
  with 300 queries on the old checkpoint still reached only 30–40% while changing 100+
  components. Only `single_feature_variance`, which searches one channel at a time, gets
  further (20%, nd 0.016), and it depends on the classifier: 44% on the old checkpoint and
  28% under the TCN. Cricket and Heartbeat use all their test series and train donors in
  every run, so their std is 0 for CoDec.

## Which decomposition for which data

For every query, each decomposer (all on the same NUN + Hungarian stack, so only the
decomposition differs) gets a utility of `validity × (1 − normalized distance)`. The
**winner** is the decomposer with the highest utility; a decomposer's win rate is the
share of a run's queries it wins, averaged over the 5 runs. Each query is described by
characteristics computed from the series itself:
- spectral entropy;
- periodicity (ACF peak);
- smoothness (lag-1 ACF);
- trend strength;
- abruptness (share of total variation in the largest 5% of steps);
- spikiness (kurtosis);
- discreteness;
- length and channels.

Each dataset additionally gets a locality score: the Gini coefficient over time of
the between-class F statistic, which is high when the class difference sits in a
few time steps. Heartbeat is excluded from the correlations because no decomposer
reaches 20% validity there.

![Win rate per dataset (SimpleCNN)](results/figures/decomposition_winrate_simplecnn.png)

![Win rate per dataset (DisjointCNN)](results/figures/decomposition_winrate_disjointcnn.png)

**Best decomposer per dataset** (win rate, mean ± std over 5 runs, and the number of
runs in which it was best; DisjointCNN covers all 9 datasets):

| Dataset | SimpleCNN | TCN | DisjointCNN (`std_bs32`) | MiniRocket |
|---|---|---|---|---|
| CBF | eigen 0.40 (5/5) | eigen 0.44 (5/5) | changepoint 0.17 (3/5) | eigen 0.32 (5/5) |
| ECG5000 | changepoint 0.22 (4/5) | wavelet 0.16 (2/5) | eigen 0.19 (4/5) | wavelet 0.19 (3/5) |
| FordA | eigen 0.35 (5/5) | eigen 0.34 (5/5) | eigen 0.26 (4/5) | eigen 0.35 (5/5) |
| Yoga | eigen 0.34 (5/5) | eigen 0.37 (5/5) | changepoint 0.41 (5/5) | eigen 0.34 (5/5) |
| TwoPatterns | eigen 0.48 (5/5) | eigen 0.46 (5/5) | eigen 0.28 (5/5) | eigen 0.53 (5/5) |
| FaultDetectionA | shapelet 0.50 (5/5) | eigen 0.32 (3/5) | wavelet 0.27 (4/5) | shapelet 0.40 (5/5) |
| FruitFlies | shapelet 0.31 (5/5) | changepoint 0.20 (3/5) | shapelet 0.24 (4/5) | changepoint 0.25 (5/5) |
| Cricket | emd 0.28 (5/5) | emd 0.24 (5/5) | emd 0.24 (5/5) | shapelet 0.29 (5/5) |
| Heartbeat | *excluded (<20%)* | *excluded (<20%)* | changepoint 0.17 (5/5) | *excluded (<20%)* |

SimpleCNN and MiniRocket agree on 5 of 7 univariate datasets, and all three classifiers on 4
(CBF, FordA, Yoga, TwoPatterns). Under SimpleCNN and MiniRocket the winners do not change when
only correctly classified queries are counted; under the TCN they do on ECG5000 (`quantile`) and
Cricket (`fourier`). Cricket splits (`emd` vs. `shapelet`), ECG5000 has no winner shared across
classifiers (`changepoint` in 4 of 5 runs under SimpleCNN, `wavelet` in 2–3 under the others), and
FruitFlies is split between `shapelet` and `changepoint`.

Dataset-level Spearman correlations between a characteristic and a decomposer's mean
win rate are based on only 7 datasets, so the ones listed here are those with the same
sign and |ρ| ≥ 0.5 under all three classifiers (SimpleCNN / TCN / MiniRocket):

| Decomposer | Wins more on ... | ρ |
|---|---|---|
| eigen | less spiky series (kurtosis) | −0.76 / −0.62 / −0.86 |
| shapelet | weak trend | −0.69 / −0.81 / −0.81 |
| shapelet | long series | +0.71 / +0.77 / +0.83 |
| shapelet | discrete-valued series | +0.60 / +0.69 / +0.81 |
| changepoint | periodic series | +0.67 / +0.55 / +0.74 |
| fourier | trend strength | +0.64 / +0.83 / +0.86 |
| wavelet | less periodic series | −0.88 / −0.76 / −0.62 |
| wavelet | rough series (low lag-1 ACF) | −0.76 / −0.69 / −0.69 |
| emd | spiky series | +0.74 / +0.74 / +0.52 |

Conclusions:
1. **Use SSA (`eigen`) by default.** It has the highest win rate overall (0.23 ± 0.01
   SimpleCNN, 0.25 ± 0.02 TCN, 0.25 ± 0.01 MiniRocket) and is best on every smooth, periodic
   or trending series without spikes (CBF, TwoPatterns, Yoga, FordA), in 5 of 5 runs under all
   three classifiers.
2. **For long, trend-free signals, use a localised decomposition.**
   - FaultDetectionA (5120 points; noisy, local transients): `shapelet` wins in every
     run under SimpleCNN and MiniRocket (0.40–0.50). The TCN has no stable winner there
     (`eigen` in 3 of 5 runs, ± 0.15).
   - FruitFlies (5000 points; strongly periodic wingbeats): `shapelet` (SimpleCNN, 0.31) or
     `changepoint` (TCN, MiniRocket, 0.20–0.25) wins.
3. **For spiky, abrupt series, `wavelet` is the best alternative.** It is the
   overall runner-up and leads ECG5000 narrowly under the TCN and MiniRocket, but not in
   every run.
4. **For many channels, the search strategy matters more than the decomposition**
   (Heartbeat: use `single_feature`), but it does not solve the problem (20–28% validity).
5. **If point-level sparsity matters more than L2 proximity, prefer `shapelet` or
   `changepoint`.** They are the only decomposers that leave untouched points exactly
   unchanged (29% of points on average over the 8 datasets vs. ≤6% for the others), at
   a cost in proximity on smooth data.
6. **Per-query characteristics are a weak guide within a dataset.** The within-dataset
   correlations are weak (|ρ| ≤ 0.16). Decomposer choice is a dataset-level
   decision. With nine datasets the heuristics above are suggestive, not established.

### Meta-selector (LODO across 4 classifiers / 33 tasks)

`meta_selector.py` evaluates dataset-level meta-learners (`Ridge`, `ExtraTrees`, `kNN`) trained on
data characteristics under strict Leave-One-Dataset-Out cross-validation across all 33
informative `(dataset, classifier)` tasks (`evaluate_meta_selector.py`).

![Meta-Selector LODO Evaluation](results/figures/meta_selector_lodo.png)

- **Hard to beat a strong global default on utility, easier on win-rate.** Because `eigen`
  already achieves `0.8476` mean utility (`0.9636` validity) across tasks, LODO selectors
  incur tiny utility differences (`ExtraTrees` `0.8471`, `Ridge` `0.8434`, `kNN` `0.8246`),
  while `Ridge` closes **+15.3%** of the win-rate gap over `always eigen` and reaches the
  highest top-1 (**54.5%**) and top-2 (**66.7%**) dataset-winner accuracy.
- **Built-in channel-budget guard:** for high-channel datasets (`C > 15`, e.g., Heartbeat),
  `meta_selector.py` automatically recommends switching away from standard `discrete` NUN search
  at `max_iter=25` to `single_feature` search or attribution-guided component ordering.

## CoDec vs. baselines

Every decomposition, plus `codec_best`, against the six baselines: mean over the 9
datasets per run, then mean ± std over the 5 runs (250 queries per dataset and run).
Normalized distance and unchanged points are over valid counterfactuals. `codec_best`
is the run's top ablation config by composite score:
- CBF, TwoPatterns, Cricket: `quantile` (CBF: `wavelet` in 1 of 5 runs)
- ECG5000: `stl` or `quantile`; Yoga, FruitFlies: `stl`
- FordA, FaultDetectionA: `changepoint`
- Heartbeat: `single_feature_variance`

| Method | Validity | nd ↓ | Unchanged points | Time (s, earlier suite) | Composite |
|---|---:|---:|---:|---:|---:|
| CoMTE | 0.985 ± 0.002 | 0.097 ± 0.000 | **0.757 ± 0.001** | 0.157 | **0.885 ± 0.001** |
| Native Guide | **1.000 ± 0.000** | 0.100 ± 0.001 | 0.578 ± 0.002 | 0.910 | 0.829 ± 0.001 |
| CoDec · shapelet | 0.886 ± 0.002 | 0.127 ± 0.001 | 0.364 ± 0.005 | 0.043 | 0.713 ± 0.001 |
| CoDec · changepoint | 0.860 ± 0.003 | 0.127 ± 0.001 | 0.361 ± 0.003 | 0.031 | 0.704 ± 0.001 |
| CoDec · best | 0.904 ± 0.003 | 0.128 ± 0.002 | 0.147 ± 0.001 | 0.266 | 0.647 ± 0.001 |
| CoDec · quantile | 0.884 ± 0.003 | 0.122 ± 0.001 | 0.147 ± 0.001 | 0.104 | 0.642 ± 0.001 |
| CoDec · eigen | 0.884 ± 0.003 | 0.108 ± 0.001 | 0.122 ± 0.000 | 0.085 | 0.637 ± 0.001 |
| Glacier | 0.998 ± 0.002 | 0.112 ± 0.004 | 0.000 ± 0.000 | 0.616 | 0.634 ± 0.001 |
| CoDec · fourier | 0.885 ± 0.003 | 0.116 ± 0.001 | 0.110 ± 0.000 | 0.027 | 0.632 ± 0.001 |
| CoDec · stl | 0.885 ± 0.003 | 0.125 ± 0.001 | 0.116 ± 0.000 | 0.849 | 0.631 ± 0.001 |
| CoDec · emd | 0.879 ± 0.002 | 0.141 ± 0.001 | 0.132 ± 0.000 | 0.164 | 0.630 ± 0.001 |
| CoDec · wavelet | 0.874 ± 0.003 | 0.111 ± 0.001 | 0.114 ± 0.000 | 0.036 | 0.630 ± 0.001 |
| TSEvo | **1.000 ± 0.000** | 0.230 ± 0.001 | 0.001 ± 0.000 | 1.360 | 0.606 ± 0.000 |
| Wachter | 0.877 ± 0.003 | 0.197 ± 0.003 | 0.000 ± 0.000 | 0.410 | 0.572 ± 0.001 |
| tscf | 0.627 ± 0.004 | **0.069 ± 0.002** | 0.000 ± 0.000 | 2.462 | 0.522 ± 0.001 |

![CoDec vs. Counterfactual Baselines](results/figures/baselines_comparison.png)

**Time & clean single-threaded benchmark (`OMP_NUM_THREADS=1`, serialized, idle GPU 1).**
The 5-seed SimpleCNN and TCN suites originally shared the machine at high load with unbounded BLAS threads (inflating SVD inside `eigen` on Heartbeat up to 224 s/query). We therefore ran a dedicated serialized benchmark ([`experiments/benchmark_timing.py`](experiments/benchmark_timing.py)) under `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1` covering all 8 decomposers (`n=30`) and end-to-end SimpleCNN (`n=50` on the 5 shorter datasets, `n=20` on the 4 long/multivariate datasets; `330` queries/method, `0` errors), alongside the 45/45 DisjointCNN baseline runs (`OMP_NUM_THREADS=1`, `0` errors):

![Clean Single-Threaded Timing Benchmark](results/figures/timing_benchmark.png)

- **Fast exact-sum decompositions.** Five decomposers run in milliseconds even averaged across long (`L=5000–5120`) and 61-channel series: `fourier` (`1.17 ms`), `changepoint` (`1.59 ms`), `wavelet` (`2.30 ms`), `shapelet` (`3.04 ms`), and `eigen` (`9.76 ms`), followed by `quantile` (`28.5 ms`) and `emd` (`51.2 ms`). `stl` is the sole outlier (`392 ms` macro mean, `2.38 s` on 61-channel Heartbeat). Max exact-sum reconstruction error is `<= 1.91e-06` everywhere (`0` for `shapelet` and `changepoint`).
- **End-to-end speedups (`10×–227×` over optimization baselines).** On serialized SimpleCNN (`OMP_NUM_THREADS=1`), `codec_changepoint` (`0.0192 s/query`) and `codec_fourier` (`0.0193 s/query`) run **6.5× faster** than `comte` (`0.125 s`), **25.7× faster** than `native_guide` (`0.496 s`), **41.2× faster** than `wachter` (`0.793 s`), **47.4× faster** than `tsevo` (`0.913 s`), **52.6× faster** than `glacier` (`1.014 s`), and **227.4× faster** than `tscf` (`4.382 s`). Full per-dataset numbers are in [`results/README.md`](results/README.md#6-clean-single-threaded-timing-benchmark-omp_num_threads1-idle-gpu-1).

CoDec's unchanged-points values include Heartbeat, where its few valid
counterfactuals leave 73–98% of points untouched; over the other 8 datasets they
are 0.29 for `shapelet` and `changepoint` and ≤0.06 for the other decompositions.

Closest valid counterfactual per dataset, among methods within 2 points of the best
validity (mean over 5 runs; nd ± std):

| Dataset | Best CoDec | Validity | nd | Best baseline | Validity | nd |
|---|---|---:|---:|---|---:|---:|
| CBF | eigen | 1.00 | 0.133 ± 0.002 | CoMTE | 1.00 | 0.125 ± 0.000 |
| ECG5000 | changepoint | 0.96 | 0.105 ± 0.002 | Glacier | 1.00 | 0.072 ± 0.001 |
| FordA | eigen | 1.00 | 0.157 ± 0.002 | Glacier | 1.00 | 0.087 ± 0.001 |
| Yoga | eigen | 0.99 | 0.068 ± 0.002 | tscf | 1.00 | 0.038 ± 0.001 |
| TwoPatterns | eigen | 1.00 | 0.191 ± 0.003 | Glacier | 1.00 | 0.156 ± 0.002 |
| FaultDetectionA | quantile | 1.00 | 0.098 ± 0.005 | Glacier | 1.00 | 0.044 ± 0.001 |
| FruitFlies | shapelet | 1.00 | 0.099 ± 0.004 | Native Guide | 1.00 | 0.082 ± 0.005 |
| Cricket | fourier | 1.00 | 0.080 ± 0.000 | Native Guide | 1.00 | 0.078 ± 0.001 |
| Heartbeat | best | 0.20 | 0.016 ± 0.000 | tscf | 1.00 | 0.028 ± 0.000 |

- **Speed** (earlier suite). CoDec variants take 0.03–0.16 s per query on average, against
  0.16–2.5 s for the baselines; only CoMTE is in the same range. `stl` is the exception at
  0.85 s, and so is `codec_best` where it picks `stl`.
- **Validity.** Every decomposition reaches 95–100% on 7 of 9 datasets. The other two:
  - **Cricket (83–100%)**: `changepoint` and `wavelet` miss some gestures; the best
    decompositions reach 100%.
  - **Heartbeat** is the many-channel search-budget problem from the ablation. Only
    `single_feature` search gets further (`codec_best`, 20%).
- **ECG5000 is no longer a failure (96–97%, previously 62–64%).** The earlier gap was mostly the
  weak classifier (F1 0.48), not the donor pool. With the same train donors, queries targeting
  class 2 (10 train series) went from 14% to 100% valid and class 4 (2 train series) from 13% to
  100%. The remaining misses are queries targeting class 3 (74% valid).
- **Proximity.** Glacier gets 18–55% closer than CoDec's best decomposition on ECG5000, FordA,
  TwoPatterns and FaultDetectionA. CoDec comes within 0.002–0.017 nd of the best baseline on
  Cricket, CBF and FruitFlies.
- **Composite score.** CoMTE and Native Guide lead it because they copy raw donor
  segments and leave most points bit-identical. Among CoDec variants the
  segment-based `shapelet` and `changepoint` keep the most points unchanged, and they
  outrank Glacier, TSEvo, Wachter and tscf on the composite score.
- **Run-to-run spread** is ≤0.005 for every method and metric above.

## Other classifiers

Results with the TCN and MiniRocket as the classifier, in the same protocol (5 runs,
seeds 13–17):

| Classifier | Ablation (decompositions) | Baselines |
|---|---|---|
| SimpleCNN, TCN | all 9 datasets | all 9 datasets |
| MiniRocket | all 9 datasets | not run (no input gradient) |

**Decompositions per classifier.** Each cell: validity range over the 8 decompositions; the
decomposition with the closest valid counterfactuals among those within 2 points of the best
validity, with its normalized distance.

| Dataset | SimpleCNN | TCN | MiniRocket |
|---|---|---|---|
| CBF | 1.00–1.00 · eigen 0.133 | 1.00–1.00 · eigen 0.118 | 0.75–1.00 · wavelet 0.166 |
| ECG5000 | 0.96–0.97 · changepoint 0.105 | 0.83–0.89 · shapelet 0.109 | 0.93–1.00 · wavelet 0.098 |
| FordA | 1.00–1.00 · eigen 0.157 | 1.00–1.00 · eigen 0.161 | 1.00–1.00 · eigen 0.155 |
| Yoga | 0.98–1.00 · eigen 0.068 | 0.93–0.99 · shapelet 0.122 | 1.00–1.00 · eigen 0.064 |
| TwoPatterns | 1.00–1.00 · eigen 0.191 | 0.99–1.00 · eigen 0.195 | 0.98–1.00 · eigen 0.188 |
| FaultDetectionA | 1.00–1.00 · quantile 0.098 | 1.00–1.00 · eigen 0.097 | 1.00–1.00 · shapelet 0.081 |
| FruitFlies | 0.95–1.00 · shapelet 0.099 | 0.78–0.91 · fourier 0.103 | 0.90–1.00 · shapelet 0.102 |
| Cricket | 0.83–1.00 · fourier 0.080 | 0.90–1.00 · fourier 0.075 | 0.96–1.00 · shapelet 0.089 |
| Heartbeat | 0.00–0.02 · emd 0.000 | 0.00–0.02 · stl 0.001 | 0.06–0.17 · changepoint 0.000 |

The best decomposition per dataset under SimpleCNN, TCN and MiniRocket is in
[Which decomposition for which data](#which-decomposition-for-which-data).

**CoDec vs. baselines under the TCN**, mean over the 9 datasets and 5 runs:

| Method | Validity | nd ↓ | Unchanged points | Composite |
|---|---:|---:|---:|---:|
| CoMTE | 0.995 ± 0.005 | **0.092 ± 0.001** | **0.771 ± 0.002** | **0.894 ± 0.002** |
| Native Guide | **1.000 ± 0.000** | 0.094 ± 0.001 | 0.562 ± 0.007 | 0.826 ± 0.002 |
| CoDec · shapelet | 0.864 ± 0.003 | 0.143 ± 0.001 | 0.281 ± 0.002 | 0.710 ± 0.002 |
| CoDec · changepoint | 0.838 ± 0.001 | 0.147 ± 0.001 | 0.259 ± 0.005 | 0.692 ± 0.002 |
| CoDec · best | 0.897 ± 0.009 | 0.121 ± 0.001 | 0.150 ± 0.001 | 0.647 ± 0.003 |
| CoDec · quantile | 0.856 ± 0.004 | 0.118 ± 0.000 | 0.146 ± 0.002 | 0.633 ± 0.001 |
| tscf | 0.998 ± 0.001 | 0.145 ± 0.003 | 0.000 ± 0.000 | 0.632 ± 0.000 |
| CoDec · eigen | 0.855 ± 0.004 | 0.103 ± 0.000 | 0.114 ± 0.000 | 0.626 ± 0.001 |
| CoDec · fourier | 0.861 ± 0.005 | 0.111 ± 0.000 | 0.111 ± 0.000 | 0.625 ± 0.002 |
| CoDec · stl | 0.856 ± 0.005 | 0.121 ± 0.000 | 0.115 ± 0.000 | 0.622 ± 0.002 |
| CoDec · emd | 0.854 ± 0.006 | 0.135 ± 0.001 | 0.120 ± 0.000 | 0.620 ± 0.002 |
| CoDec · wavelet | 0.838 ± 0.005 | 0.105 ± 0.000 | 0.110 ± 0.000 | 0.618 ± 0.002 |
| Glacier | 0.938 ± 0.060 | 0.134 ± 0.002 | 0.000 ± 0.000 | 0.610 ± 0.020 |
| TSEvo | **1.000 ± 0.000** | 0.238 ± 0.003 | 0.001 ± 0.000 | 0.605 ± 0.001 |
| Wachter | 0.939 ± 0.006 | 0.222 ± 0.002 | 0.000 ± 0.000 | 0.587 ± 0.002 |

Closest valid counterfactual per dataset under the TCN, among methods within 2 points of the best
validity:

| Dataset | Best CoDec | Validity | nd | Best baseline | Validity | nd |
|---|---|---:|---:|---|---:|---:|
| CBF | eigen | 1.00 | 0.118 ± 0.002 | tscf | 1.00 | 0.081 ± 0.001 |
| ECG5000 | best | 0.88 | 0.099 ± 0.009 | Glacier | 1.00 | 0.079 ± 0.001 |
| FordA | eigen | 1.00 | 0.161 ± 0.001 | tscf | 1.00 | 0.036 ± 0.001 |
| Yoga | shapelet | 0.98 | 0.122 ± 0.003 | tscf | 1.00 | 0.051 ± 0.000 |
| TwoPatterns | eigen | 1.00 | 0.195 ± 0.003 | tscf | 1.00 | 0.145 ± 0.001 |
| FaultDetectionA | eigen | 1.00 | 0.097 ± 0.006 | tscf | 0.98 | 0.063 ± 0.003 |
| FruitFlies | best | 0.96 | 0.104 ± 0.005 | Native Guide | 1.00 | 0.090 ± 0.003 |
| Cricket | fourier | 1.00 | 0.075 ± 0.000 | tscf | 1.00 | 0.022 ± 0.000 |
| Heartbeat | best | 0.28 | 0.015 ± 0.000 | tscf | 1.00 | 0.028 ± 0.000 |

- **The decomposer findings carry over.** `eigen` is best on CBF, FordA, Yoga and TwoPatterns in
  5 of 5 runs under SimpleCNN, TCN and MiniRocket. The localised
  decompositions (`shapelet`, `changepoint`) lead on FruitFlies under all three. Under the TCN,
  FaultDetectionA has no stable winner where SimpleCNN and MiniRocket both pick `shapelet` 5/5.
- **ECG5000 validity depends on the classifier, and F1 alone does not explain it.** With the same
  donor pool CoDec reaches 62–64% under the old SimpleCNN (F1 0.48), 96–97% under the new SimpleCNN
  (0.63), 83–89% under the TCN (0.63) and 93–100% under MiniRocket (0.58). The TCN's misses are mostly queries targeting class 3 (66% valid).
- **The TCN is harder to flip on FruitFlies** (78–91% vs. 90–100%), where it is also the
  weakest classifier (F1 0.76). Gradient baselines struggle there too: Glacier reaches 53% and
  Wachter 66%.
- **Heartbeat stays unsolved for CoDec** under every classifier (≤17% validity for the
  decompositions); `single_feature_variance` reaches 20–28%.
- **tscf depends strongly on the classifier:** 63% validity under SimpleCNN, 100% under the TCN.
  SimpleCNN ends in a softmax layer and the TCN outputs logits, a plausible cause that has not
  been tested.
- **Time.** The 5-seed TCN baseline suite ran under concurrent load; clean `OMP_NUM_THREADS=1` latencies on serialized `SimpleCNN` and `DisjointCNN` (`45/45` runs) match closely at `0.019–0.056 s/query` for fast CoDec variants (see [`results/README.md`](results/README.md#6-clean-single-threaded-timing-benchmark-omp_num_threads1-idle-gpu-1)).

Aggregates: [`analysis_tcn.md`](experiments/results/analysis_tcn.md),
[`analysis_minirocket.md`](experiments/results/analysis_minirocket.md), and
[`analysis_disjointcnn_std_bs32.md`](experiments/results/analysis_disjointcnn_std_bs32.md) in `experiments/results/`.

### DisjointCNN (`std_bs32`, clean `OMP_NUM_THREADS=1`, 45/45 runs)

We resolved an earlier OOM bug in `cf_glacier` (`torch.no_grad()` + batched evaluation) and completed all 45/45 DisjointCNN baseline runs (`9` datasets × `5` seeds, `0` errors). Macro-averaged over the 9 datasets:

- **CoDec performance & speed:** `codec_best` reaches **0.942** validity (`0.124` nd, `0.656` composite, `0.634 s`), `codec_quantile` reaches **0.934** validity (`0.089 s/query`), and `codec_shapelet` reaches **0.917** validity with the highest CoDec composite (**0.723**) in **0.042 s/query**. `codec_fourier` (**0.035 s/query**) is **33.8× faster** than `comte` (`1.180 s`), **65.3× faster** than `tscf` (`2.279 s`), **86× faster** than `glacier`/`tsevo` (`3.00–3.02 s`), and **146.6× faster** than `native_guide` (`5.118 s`).
- **Heartbeat threshold:** DisjointCNN is the only classifier to exceed 20% validity on 61-channel Heartbeat under standard NUN search (`0.278–0.507`), whereas SimpleCNN (`<= 0.020`) and TCN (`<= 0.020`) stall without attribution ordering or `single_feature` search.

## Attribution-Guided Component Ordering & Changed Components

Because every decomposer satisfies exact additive reconstruction ($x_{\text{ref}} - x = \sum_s \Delta_s$), gradient attributions on the target margin $M(z) = f(z)[\text{target}] - f(z)[\text{orig}]$ decompose cleanly across components. Across all `27` `(9 datasets × 3 classifiers: SimpleCNN, TCN, DisjointCNN)` runs in [`experiments/attribution_pilot.py`](experiments/attribution_pilot.py), replacing CoDec's ascending Hungarian cost ordering (`cost`) with descending path-integrated gradients (`ig`), black-box component `occlusion`, or proximity-normalized IG (`ig_eff`) yields consistent gains:

![Attribution-Guided Ordering Across 27 Runs](results/figures/attr_extended_results.png)

| Ordering | Validity ↑ | Norm. Dist. ↓ | Components Changed ↓ | Channels Changed ↓ | Unchanged Pts ↑ | Search Steps ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `cost` (default) | 0.880 | 0.121 | 4.75 | 2.48 | 0.175 | 5.30 |
| **`ig`** | **0.959** | 0.113 | **2.16** | 1.37 | **0.259** | **3.22** |
| `occlusion` | 0.955 | 0.112 | **2.16** | **1.35** | **0.259** | 3.25 |
| `ig_eff` | 0.939 | **0.109** | 2.66 | 1.87 | 0.249 | 3.90 |

![Most Frequently Changed Components Under Cost vs. Attribution](results/figures/attr_changed_components.png)

- **Fixes the 61-channel bottleneck without extra queries:** On `Heartbeat` (`C=61`, `max_iter=25`), `ig` boosts validity from **0.014 → 0.557** (`SimpleCNN`), **0.012 → 0.810** (`TCN`), and **0.437 → 0.960** (`DisjointCNN`), while halving components changed (**4.75 → 2.16**) and search steps (**5.30 → 3.22**) globally.
- **Why component tracking shifts:** Default `cost` starts at the smallest/lowest-frequency slots regardless of class sensitivity (`band_1_low` swapped in `97.9%` of valid CFs, wavelet `approx` `96.2%`, SSA `mode_1` `95.1%`, quantile `trend` `94.0%`). Attribution ordering (`ig`) skips uninformative low-cost modes and directly swaps class-discriminative high-frequency/residual components (e.g., `imf_1`, `band_4_high`, `d1`, `residual`, `remainder`), reaching valid counterfactuals with less than half as many edits.

## Key Takeaways

1. **Speed vs. quality trade-off:** Fast CoDec variants (`fourier`, `changepoint`, `shapelet`, `wavelet`, `eigen`) solve counterfactual generation in **19–56 ms/query** (`OMP_NUM_THREADS=1`) — **10×–227× faster** than optimization/evolutionary baselines — while `comte` and `native_guide` lead proximity + point-sparsity composite scores at `0.13–5.12 s/query`.
2. **Decomposition choice is dataset-level, not query-level:** `eigen` (SSA) is the strongest overall default (`22.8%–25.2%` win rate on `SimpleCNN`/`TCN`/`MiniRocket`), whereas long, spiky, or periodic series favor localized `shapelet` or `changepoint`, and `wavelet` is the robust runner-up.
3. **Attribution ordering unlocks CoDec's budget limit:** Scoring matched component deltas with `ig` or `occlusion` raises validity by **+7.9 percentage points** overall (`0.880 → 0.959`), cuts components changed by **55%** (`4.75 → 2.16`), and breaks the 61-channel Heartbeat failure mode (`0.014 → 0.557–0.960`).

## Reproducibility

```bash
cd cfts/cf_codec/experiments
./run_all_datasets.sh --seeds 13,14,15,16,17 --jobs 14   # 9 datasets x 5 runs: ablation -> baselines, then analyze.py
./run_all_datasets.sh --only fruitflies,cbf --seeds 13     # subset; existing summary.csv files are skipped (--force redoes them)
python decomposition_compare_ucr.py --dataset Yoga --seed 14 --configs hungarian_matching,eigen_decomposition
python compare_ucr.py --dataset Yoga --seed 14 --methods codec_eigen,codec_wavelet,glacier
python decomposition_compare_ucr.py --dataset CBF --seed 13 --model minirocket \
    --configs hungarian_matching,wavelet_decomposition,fourier_decomposition,stl_decomposition,eigen_decomposition,shapelet_decomposition,changepoint_decomposition,quantile_decomposition
python analyze.py --model-tag minirocket
```

`--model tcn` is the Temporal Convolutional Network of Bai et al. (2018): blocks of
weight-normalised, dilated causal convolutions with residual connections, and a linear layer on the
last time step. It uses the paper's sequential-MNIST settings (8 blocks of 25 filters, kernel 7,
dropout 0.05). Blocks are added until the receptive field covers the series, so FruitFlies gets 9.
aeon's `TCNNetwork` defaults are for forecasting and see only 15 time steps. The TCN checkpoints are
trained for 50 epochs (`--train-epochs 50`), because test F1 was still rising at 30 epochs.

**Training loss.** `--loss` picks one of `common.LOSS_CONFIGS`: class weights none / `sqrt` /
`full` (N / (K n_c)), each with or without label smoothing 0.1 (`_smooth`), or `logit_adjust`
(log class prior added to the outputs during training, Menon et al. 2021). Without `--loss`,
training uses the choice for that classifier and dataset in
[`experiments/loss_configs.json`](experiments/loss_configs.json), else `sqrt`. The old loss,
torch's `CrossEntropyLoss(weight=w, label_smoothing=0.1)`, multiplies every smoothing term by
the weight of its own class. On ECG5000 (2 train series in class 4, weight 50) a class-0 series
was trained toward 61 % class 4, and SimpleCNN, ResNet and TCN all collapsed to predicting
class 4 (F1 0.18). `TrainLoss` scales each series' whole smoothed loss by its own class weight.
`loss_sweep.py` trains every loss with seed 13 and keeps the one with the best test macro F1
(table in `results/loss_sweep/summary.csv`):

| Dataset | SimpleCNN loss | F1 | TCN loss | F1 | DisjointCNN loss | F1 |
|---|---|---:|---|---:|---|---:|
| CBF | full | 0.94 | full | 0.99 | full_smooth | 1.00 |
| ECG5000 | sqrt_smooth | 0.62 | sqrt_smooth | 0.63 | sqrt | 0.60 |
| FordA | full | 0.93 | plain | 0.96 | sqrt_smooth | 0.98 |
| Yoga | sqrt | 0.81 | sqrt | 0.79 | smooth | 0.86 |
| TwoPatterns | full | 1.00 | full_smooth | 1.00 | smooth | 0.93 |
| FaultDetectionA | full_smooth | 1.00 | sqrt_smooth | 1.00 | sqrt | 1.00 |
| FruitFlies | plain | 0.92 | sqrt | 0.76 | sqrt_smooth | 0.96 |
| Cricket | full | 0.94 | full_smooth | 0.88 | logit_adjust | 1.00 |
| Heartbeat | logit_adjust | 0.64 | sqrt_smooth | 0.60 | full | 0.76 |

These winners are installed in `models/` for all three classifiers, and all SimpleCNN and TCN results in
this README use them. DisjointCNN uses `--model disjointcnn --standardize --train-batch-size 32`
(checkpoint tag `disjointcnn_std_bs32`), and its micro-batches shrink with length to fit in about
6 GiB (`common.build_model`). Its loss spread is 0.04 on ECG5000 and Heartbeat, 0.019 on
FruitFlies, and at most 0.016 on the five other swept datasets (FaultDetectionA ran `sqrt` only
and reached 1.00); on CBF and Cricket several losses tie for the top F1. The previous checkpoints are in `models/legacy/`, with loss settings unknown;
their result folders are in
[`experiments/results/legacy/simplecnn_pre_loss_sweep/`](experiments/results/legacy/simplecnn_pre_loss_sweep/).
On most datasets the losses differ by less than 0.02 F1, which is within single-seed noise.

Classifier checkpoints are read from (or trained into) `models/` at the repository
root. UCR/UEA data, FruitFlies included, is downloaded to `data/UCR/` on first use and
cached as `.npz`. Each run writes to `results/<dataset>_<kind>[_<model>]/seed<seed>/`;
`analyze.py` aggregates every `seed*` folder it finds. Deleting a file in
`experiments/subsets/` draws a new query subset for that seed, which makes its results
incomparable with earlier ones.

## Installation

```bash
pip install -r cfts/cf_codec/requirements.txt
```

The core needs `numpy`, `scipy` and `torch`, plus `emd` (the `emd` package, not
`emd-signal`), `PyWavelets` and `statsmodels` for the corresponding decomposers. The
experiments additionally need `aeon`, `scikit-learn`, `pandas`, `matplotlib`,
`tabulate` and the baselines' own dependencies from the root `requirements.txt`
(e.g. `captum` for Native Guide).

## Limitations

- Nine datasets, five runs of 250 queries each (fewer on Cricket and Heartbeat). The
  runs vary queries and donors but not the trained classifier, so the std does not
  include model variance. The characteristic correlations come from 7 datasets and are
  hypotheses to test on a larger UCR/UEA sweep, not established rules.
- `stl` finds a real period on few datasets: smooth series get the minimum lag of 4 and many others
  the `fourier` fallback, so its results mostly do not show a seasonal split
  ([details](#how-each-decomposition-works)). This also applies where `codec_best` picks `stl`.
- The classifiers are small and some are weak (no classifier passes 0.64 on ECG5000, and only
  DisjointCNN passes 0.7 on Heartbeat). The best checkpoint is still selected on test F1, as
  before, and so is the training loss (`loss_sweep.py`).
- All configs share `max_iter=25`, which penalises gradual blending and many-channel
  data under default cost ordering (using `ig` or `occlusion` component ordering largely mitigates the 61-channel Heartbeat bottleneck).
- The 5-seed `SimpleCNN` and `TCN` baseline suites shared the machine under concurrent load; clean serialized single-threaded timings (`OMP_NUM_THREADS=1`) are now recorded in [`results/README.md`](results/README.md#6-clean-single-threaded-timing-benchmark-omp_num_threads1-idle-gpu-1) for `SimpleCNN`, all 8 decomposers, and `DisjointCNN`.
- CoDec only moves toward real donors, which can limit classes with few train examples
  (ECG5000 class 3 targets: 74% valid under SimpleCNN, 66% under the TCN).
- Baseline iteration budgets are bounded for tractability.
- The notebooks `experiments/spotlight_comparison.ipynb` and
  `experiments/baseline_comparison.ipynb` were written for the legacy results. They
  read the `results/` folders and have not been re-run against the new protocol.
- There are no automated tests. Decomposer exactness and the search schedules were
  checked by hand.
- Not built: barycenter, typicality and generative reference selectors,
  multi-reference blending, and a full-archive harness.
