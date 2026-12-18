# CoDec — Implementation Workplan

**CoDec** (Counterfactual Decomposition) generalizes IMFACT — a single-decomposition (EMD),
single-reference (NUN), greedy index-matched counterfactual method for time series
classifiers — into a modular framework where reference selection, decomposition,
matching, and perturbation are all swappable and empirically validated.

This document is a build plan for a coding agent. It defines module contracts first,
then a phased implementation order, then acceptance criteria per phase. Follow the
phases in order — later phases assume earlier interfaces are stable.

---

## Implementation status

This plan is kept as the original design record; **status notes below each
phase/section describe what was actually built**, which in several places
deliberately diverges from the initial sketch or extends beyond the initial plan.
See [`../README.md`](../README.md) for the live usage docs and insights,
[`../results/README.md`](../results/README.md) for git-tracked consolidated
tables and figures, [`../presentation/CoDec_paper_progress_2026-11.pdf`](../presentation/CoDec_paper_progress_2026-11.pdf)
for the benchmark progress slides, and
[`../presentation/CoDec_update_2026-11_12.pdf`](../presentation/CoDec_update_2026-11_12.pdf)
for the latest update slides.

| Phase | Status |
|---|---|
| §2 Core interfaces | **Done:** built as a lean 4-file core (`codec.py`, `decompositions.py`, `matching.py`, `meta_selector.py`), with `match()` as a function and a unified schedule loop in `CoDecPipeline.run()` |
| Phase 0 (data access) | **Partial:** 9 benchmark datasets (added FruitFlies, Cricket, Heartbeat) loaded via `experiments/common.py` with `.npz` caching and fixed class-balanced `experiments/subsets/<dataset>_seed<seed>.json`; no 158-dataset archive registry |
| Phase 1 (decomposition) | **Done:** all 8 decomposers built and exact (`max_recon_err <= 1.91e-06`) in `decompositions.py`, verified in clean `OMP_NUM_THREADS=1` micro-benchmark (`benchmark_timing.py`: fast decomposers `1.17–9.76 ms/series`); open `STLDecomposer.estimate_period()` caveat documented |
| Phase 2 (reference selection) | **Partial:** `nun`, `hybrid`, and `composite` folded into `CoDecPipeline` (`codec.py`); `references.py` removed; Barycenter / Typicality / generative selectors not built |
| Phase 3 (matching) | **Done:** `match()` in `matching.py` with `index` and `hungarian` + 4 cost functions (`dominant_frequency`, `energy`, `spectral_similarity`, `l2_distance`) |
| Phase 4 (perturbation + search loop) | **Partial:** `perturbation.py` folded into blend weights inside `CoDecPipeline.run()` driven by 4 schedule generators (`discrete`, `graduated`, `coarse_to_fine`, `single_feature`); attribution-guided component ordering (`occlusion`, `ig`, `ig_eff`) prototyped in `attribution_pilot.py` (fold-in to `CoDecPipeline` pending) |
| Phase 5 (evaluation harness) | **Done:** 5-seed protocol across 9 datasets × 4 classifiers (**SimpleCNN**, **TCN**, **DisjointCNN `std_bs32`** 45/45 ablation + 45/45 baselines with 0 errors after `cf_glacier` OOM fix, and **MiniRocket** ablation) + clean serialized `OMP_NUM_THREADS=1` timing benchmark (`benchmark_timing.py`) + git-tracked `results/README.md` & `results/figures/` (`make_results_figures.py`); no 158-dataset `run_archive.py` |
| Phase 6 (heuristic & meta-selector) | **Done:** uniform cross-product + `experiments/analyze.py` expanded to 4 classifiers / 33 informative tasks + strict LODO meta-selector (`meta_selector.py`, `evaluate_meta_selector.py`) |
| Phase 7 (extended: attribution ordering) | **Done:** prototype complete across 27/27 tasks (9 datasets × 3 classifiers in `attribution_pilot.py`, including changed-component tracking); folding into `CoDecPipeline` pending |
| §4 checklist items 1–2 (Hungarian, composite) | **Done** |
| §4 checklist item 3 (full archive pipeline) | **Not done:** 9 benchmark datasets only, not the 158-dataset archive |
| §4 checklist item 4 (baseline subset) | **Done:** resolved pragmatically (6 baselines in `compare_ucr.py`; team sign-off still open) |
| §5 YAML config schema | **Not built:** CLI flags (`argparse`), `CODEC_CONFIGS`, and `loss_configs.json` instead |
| §7 Testing conventions | **Not built:** no automated `tests/` suite exists |

---

## 0. Goal and non-goals

**Goal:** a Python library that, given a fitted black-box time series classifier and a
query series, produces a valid, sparse, plausible counterfactual by decomposing the
series into components, swapping one or more components with a matched reference's
components, and recomposing.

**Non-goals (do not build unless explicitly asked):**
- No gradient-based optimization of time-series points: CoDec counterfactuals remain
  strictly donor-component swaps and blends (`cost` and black-box `occlusion`
  ordering are 100% gradient-free and work on any classifier, including MiniRocket).
  Optional gradient-based component ranking (`ig` / `ig_eff` over exact additive
  deltas) is supported for differentiable classifiers without altering the
  donor-swap perturbation mechanism.
- No new decomposition math research — wrap existing, well-tested implementations.
- No UI. This is a research/experimentation library with a CLI and a results pipeline.

---

## 1. Repository structure

```
codec/
├── codec/
│   ├── __init__.py
│   ├── pipeline.py            # CoDecPipeline orchestrator (the search loop)
│   ├── references/
│   │   ├── base.py            # ReferenceSelector ABC
│   │   ├── nun.py             # single-NUN (IMFACT baseline, implement first)
│   │   ├── composite.py       # per-component composite reference (favored)
│   │   ├── barycenter.py      # DTW/average barycenter reference
│   │   └── typicality.py      # density-anchored reference (LOF / isolation forest)
│   ├── decompositions/
│   │   ├── base.py            # Decomposer ABC (decompose / reconstruct)
│   │   ├── emd.py             # EMD / IMFs (IMFACT baseline, implement first)
│   │   ├── wavelet.py         # Wavelets / EWT
│   │   ├── fourier.py         # STFT / Fourier
│   │   ├── stl.py             # STL (trend/seasonal/residual)
│   │   ├── eigen.py           # PCA / SSA
│   │   ├── shapelet.py        # Shapelet-based "components"
│   │   ├── changepoint.py     # Changepoint segmentation
│   │   └── quantile.py        # Quantile transform / state-space
│   ├── matching/
│   │   ├── base.py            # Matcher ABC
│   │   ├── hungarian.py       # scipy.optimize.linear_sum_assignment, implement first
│   │   └── index.py           # naive index-aligned fallback
│   ├── perturbation/
│   │   ├── base.py            # Perturber ABC
│   │   ├── replace.py         # direct component replacement (implement first)
│   │   ├── interpolate.py     # gradual interpolation
│   │   └── multi_reference.py # blend across k references
│   ├── selection/
│   │   └── component_selection.py  # which component(s) to touch, retry widening
│   ├── evaluation/
│   │   ├── metrics.py         # proximity, plausibility, sparsity(by component), robustness
│   │   ├── baselines.py       # wrappers around existing TSC-CF methods
│   │   └── datasets.py        # UCR (128) + UEA (30) loaders, dataset registry
│   ├── classifier.py          # ClassifierWrapper (black-box f(x) -> class, batched)
│   └── config.py              # run-config schema (see §7)
├── experiments/
│   ├── run_single.py          # CLI: run CoDec on one dataset/config
│   ├── run_archive.py         # CLI: run across full UCR+UEA archive
│   └── configs/               # YAML configs per experiment
├── tests/
│   └── ...                    # unit tests mirroring codec/ structure
└── notebooks/
    └── decomposition_heuristic_sanity_checks.ipynb
```

**Status: deliberately not built as this nested package.** What actually shipped is
a lean 4-file core directly under `cfts/cf_codec/`:
[`codec.py`](../codec.py) (`CoDecPipeline` + `codec_cf`, with reference selection
and the unified search/blend loop folded in), [`decompositions.py`](../decompositions.py)
(all eight decomposers), [`matching.py`](../matching.py) (`match()` and
`COST_FEATURES`), and [`meta_selector.py`](../meta_selector.py) (dataset-level
decomposer + search-strategy recommender). [`../.gitignore`](../.gitignore) keeps
raw outputs (`experiments/results/`) and presentation LaTeX subdirectories
(`presentation/*/`) untracked while keeping top-level PDFs and consolidated summary
tables/figures under [`results/`](../results/) ([`results/README.md`](../results/README.md)
+ 9 figures in [`results/figures/`](../results/figures/)) tracked in Git.
The earlier `references.py`, `perturbation.py`, and `test_codec.py` files were
removed during the core simplification.

Under `cfts/cf_codec/experiments/`: [`common.py`](../experiments/common.py)
(dataset loading + `.npz` caching, fixed subsets, donor pools, classifiers,
`TrainLoss`, metrics, plots), [`decomposition_compare_ucr.py`](../experiments/decomposition_compare_ucr.py)
(strategy ablation), [`compare_ucr.py`](../experiments/compare_ucr.py) (CoDec vs.
six baselines), [`analyze.py`](../experiments/analyze.py) (cross-dataset tables
and series-characteristic analysis), [`evaluate_meta_selector.py`](../experiments/evaluate_meta_selector.py)
(strict LODO meta-selector benchmark), [`attribution_pilot.py`](../experiments/attribution_pilot.py)
(component-wise IG / occlusion ordering & changed-component tracking),
[`benchmark_timing.py`](../experiments/benchmark_timing.py) (clean serialized
`OMP_NUM_THREADS=1` micro- and end-to-end timing benchmark),
[`make_results_figures.py`](../experiments/make_results_figures.py) (generates
consolidated baseline and timing figures into `results/figures/`),
[`loss_sweep.py`](../experiments/loss_sweep.py) + [`loss_configs.json`](../experiments/loss_configs.json)
(training-loss sweep), [`run_all_datasets.sh`](../experiments/run_all_datasets.sh)
(multi-seed/GPU runner), [`subsets/`](../experiments/subsets/) (stored query subsets),
and [`results/`](../experiments/results/) (gitignored raw runs; pre-protocol runs
archived under `results/legacy/`). Two legacy notebooks (`spotlight_comparison.ipynb`,
`baseline_comparison.ipynb`) remain from the earlier setup and have not been
re-run against the new protocol. Progress slides live under
[`presentation/`](../presentation/) ([`CoDec_paper_progress_2026-11.pdf`](../presentation/CoDec_paper_progress_2026-11.pdf),
[`CoDec_update_2026-11_12.pdf`](../presentation/CoDec_update_2026-11_12.pdf)).
No `classifier.py`, `config.py`, `selection/`, `evaluation/baselines.py`,
`evaluation/datasets.py`, or `tests/` directory exist.

---

## 2. Core interfaces

Define these first. Every later phase implements against these contracts — do not let
concrete implementations leak module-specific assumptions into the pipeline.

```python
# codec/decompositions/base.py
from abc import ABC, abstractmethod
import numpy as np

class Decomposer(ABC):
    """Splits a 1D series into an ordered list of components that sum to the
    original series, and can reconstruct a series from a (possibly modified)
    component list."""

    @abstractmethod
    def decompose(self, x: np.ndarray) -> list[np.ndarray]:
        """Return components [c_1, ..., c_k, r] such that sum(components) == x
        (up to numerical tolerance). Order must be stable and comparable across
        calls on different series of the same dataset (needed by Matcher)."""

    @abstractmethod
    def reconstruct(self, components: list[np.ndarray]) -> np.ndarray:
        """Inverse of decompose: sum/recombine components back into a series."""
```

```python
# codec/matching/base.py
from abc import ABC, abstractmethod
import numpy as np

class Matcher(ABC):
    @abstractmethod
    def match(
        self, query_components: list[np.ndarray], ref_components: list[np.ndarray]
    ) -> list[tuple[int, int]]:
        """Return a list of (query_idx, ref_idx) pairs — a one-to-one assignment.
        Must handle len(query_components) != len(ref_components) (pad/drop by cost)."""
```

```python
# codec/references/base.py
from abc import ABC, abstractmethod
import numpy as np

class ReferenceSelector(ABC):
    @abstractmethod
    def select(
        self, x: np.ndarray, target_class, candidates: np.ndarray, k: int = 1
    ) -> np.ndarray | list[np.ndarray]:
        """Return either a single reference series, or (for composite strategies)
        a per-component list of donor series. Concrete return type must match
        what the configured ReferenceSelector.strategy declares — see §7."""
```

```python
# codec/perturbation/base.py
from abc import ABC, abstractmethod
import numpy as np

class Perturber(ABC):
    @abstractmethod
    def perturb(
        self, query_component: np.ndarray, ref_component: np.ndarray, **kwargs
    ) -> np.ndarray:
        """Return a new component to substitute in place of query_component."""
```

```python
# codec/pipeline.py
from dataclasses import dataclass
import numpy as np

@dataclass
class CoDecResult:
    x_cf: np.ndarray | None       # None if no valid CF found within budget
    valid: bool
    n_substitutions: int
    substituted_indices: list[int]
    proximity: float
    sparsity: int                 # count of components changed, NOT raw time points
    history: list[dict]           # one entry per search iteration, for debugging/plots

class CoDecPipeline:
    def __init__(self, decomposer, reference_selector, matcher, perturber,
                 component_selector, classifier, max_iter: int = 20):
        ...

    def run(self, x: np.ndarray, y: int, y_target: int, candidates: np.ndarray) -> CoDecResult:
        """Implements the retry loop from the CoDec Approach figure:
        select reference(s) -> decompose -> match -> select component(s) to try ->
        perturb -> reconstruct -> query classifier -> if invalid, widen component
        set or try next reference, up to max_iter -> return best valid candidate
        (or best invalid attempt + valid=False) with full CoDecResult."""
```

**Acceptance for this section:** interfaces merged, `mypy --strict` (or pyright) clean
on the `base.py` files, and a trivial `IdentityDecomposer` + `NearestNeighborReference`
+ `HungarianMatcher` + `ReplacePerturber` combination runs end-to-end in
`CoDecPipeline.run()` on a synthetic sine-wave dataset (no real data needed yet).

**Status: built as a lean functional/pipeline API; `mypy --strict` was never run.**
Actual interfaces in `cfts/cf_codec/`:
- `Decomposer` (`decompositions.py`) operates on `np.ndarray` of shape
  `(n_components, L)` rather than `list[np.ndarray]`; `reconstruct` is a static
  `sum(axis=0)`.
- `match(query, ref, method="hungarian", cost_fn="dominant_frequency")` in
  `matching.py` replaces the `Matcher` ABC and returns `(ref_index, cost)` — two
  arrays of length `len(query)` (`-1` and `UNMATCHED_COST` for unmatched rows).
- Reference selection (`"nun"`, `"hybrid"`, `"composite"`) is built directly
  into `CoDecPipeline` (`_rank_donors`, `_slots`, `_composite_slots`,
  `_references`) in `codec.py`; candidates are pre-filtered to the target class
  by the caller (`codec_cf`).
- `CoDecResult` (`codec.py`) has fields `x_cf`, `scores`, `valid`,
  `n_substitutions` (number of components touched), `substituted_components`
  (`[(channel, component_idx), ...]`), `proximity` (L2 distance),
  `reference_index` (`-1` for composite/none), and `history`. Duplicate
  `sparsity` was removed; `x_cf` is never `None` in practice (best-effort
  candidate returned with `valid=False` on budget exhaustion).
- `CoDecPipeline.__init__` takes `(decomposer, predict_fn, reference_selection="composite", matching="hungarian", cost_fn="dominant_frequency", search_strategy="discrete", blend=1.0, k=5, max_iter=20, graduated_step=0.2, escalation_levels=(0.25, 0.5, 0.75, 1.0), channel_score="variance")` —
  removed unused `widen_on_failure` and `component_order`. `predict_fn` maps
  `batch (N, C, L)` to `scores (N, n_classes)`.
- `CoDecPipeline.run(x, pool, label_orig, target_class, verbose=False)` drives
  all four search schedules (`_discrete`, `_graduated`, `_coarse_to_fine`,
  `_single_feature`) from one unified loop.

---

## 3. Phased implementation order

Each phase lists: what to build, which conversation decision it implements, and its
own acceptance test. Do not start phase *N+1* until phase *N*'s acceptance test passes.

### Phase 0 — Project setup & data access
- Add dependencies (see §6).
- Implement `codec/evaluation/datasets.py`: load any of the full **128 UCR** +
  **30 UEA** datasets by name via `aeon.datasets` (`load_classification`), returning
  `(X_train, y_train, X_test, y_test)` in a consistent shape (`n_instances, n_channels,
  n_timepoints`). Cache downloads locally.
- Register the five characteristic-spotlight datasets explicitly (used throughout
  experiments, not just decoration):

  | Dataset | Characteristic |
  |---|---|
  | CBF | shape-driven, low frequency reliance |
  | ECG5000 | morphology-critical |
  | FordA | frequency-heavy, noisy |
  | Yoga | subtle amplitude / shape |
  | TwoPatterns | synthetic, controlled |

- **Acceptance:** `load_dataset("CBF")` and `load_dataset("FordA")` both return
  correctly shaped arrays; `list_full_archive()` returns 158 dataset names.

**Status: partially built — 9 datasets in `experiments/common.py`, no 158-dataset archive registry.**
`common.load_split()` loads UCR/UEA splits via `aeon.datasets.load_classification`
(with a manual zip download fallback from `timeseriesclassification.com`) and
caches every split as `.npz` next to the `.ts` files (critical for large files
like FruitFlies' 1 GB text splits). The benchmark suite grew from the 5 original
spotlight datasets to **9 datasets**: CBF, ECG5000, FordA, Yoga, TwoPatterns,
FaultDetectionA (5120 pts), FruitFlies (5000 pts, 17,259 train/test), Cricket
(6 channels, 12 classes), and Heartbeat (61 channels). Fixed class-interleaved
query subsets are stored per `(dataset, seed)` in
`experiments/subsets/<dataset>_seed<seed>.json`. No `list_full_archive()` /
158-dataset registry exists.

### Phase 1 — Decomposition module (generalizes IMFACT's "Dual Decomposition")
Implement decomposers in this order, matching the heuristic table (see the
"Choosing a Decomposition" slide) so each is testable against the dataset it's meant for:

1. `EMDDecomposer` (wraps `PyEMD.EMD`) — the IMFACT baseline. Must exactly reproduce
   IMFACT's IMF ordering/behavior for regression testing against the original method.
2. `WaveletDecomposer` (PyWavelets, multi-level DWT or EWT approx) — multi-scale,
   non-stationary oscillations.
3. `FourierSTLDecomposer` — trend + seasonal structure. Prefer `statsmodels`' `STL`
   when the series has a defined period; fall back to STFT (`scipy.signal.stft`)
   otherwise.
4. `EigenDecomposer` — PCA/SSA for correlated multivariate signals (needed once UEA
   multivariate data enters the pipeline).
5. `ShapeletDecomposer` — discriminative local shape. Components here are not
   required to be strictly additive; document the reconstruction approximation used.
6. `ChangepointDecomposer` (via `ruptures`) — abrupt regime shifts / level changes.
7. `QuantileDecomposer` — heavy noise, few clean repeating patterns.

- **Acceptance:** for each decomposer, `reconstruct(decompose(x))` reconstructs `x`
  within a documented tolerance (exact for additive methods like EMD/wavelets/STL;
  approximate and explicitly flagged for shapelet/changepoint). Unit test each
  decomposer on its matching spotlight dataset from the table above.

**Status: all 8 built in `decompositions.py`, exact reconstruction verified for every one.**
`ShapeletDecomposer` and `ChangepointDecomposer` both reconstruct exactly by
construction (mask-to-zero + sum, every raw point belongs to one component).
`FourierSTLDecomposer` shipped as `FourierDecomposer` and `STLDecomposer` (the
latter falls back to `FourierDecomposer` when no period is detected);
`EMDDecomposer` wraps `emd.sift.sift` (not `PyEMD.EMD`).

Updates and open issue from the decomposer revision:
- **Resolved — `FourierDecomposer`:** replaced the masked STFT (whose bands
  reached ±88 on ±1.5 signals and L2 ≈ 300 on FaultDetectionA) with 4 disjoint,
  log-spaced bands of the real FFT (`rfft`/`irfft`). No band can exceed the
  signal's energy.
- **Resolved — `ChangepointDecomposer`:** replaced `ruptures` PELT (`jump=1`,
  ~1,466 s/query on FaultDetectionA) with a pure-NumPy $O(L)$-per-split
  `binary_segmentation` (~1 ms/query). FaultDetectionA now runs normally, and
  `ruptures` is no longer a dependency.
- **Vectorized:** SSA diagonal averaging in `EigenDecomposer` (convolution) and
  the sliding-window scan in `ShapeletDecomposer`.
- **Open — `STLDecomposer` period estimation:** `estimate_period()` picks the
  highest ACF from `min_period=4` upward, returning period 4 on smooth series
  (Yoga 100%, Cricket 99%, ECG5000 98%, CBF 90%, TwoPatterns 86%) and triggering
  the `fourier` fallback on non-periodic ones (FaultDetectionA 80%, Heartbeat
  58%). Only FruitFlies (94%) and FordA (82%) get a real seasonal split. Kept
  unchanged so current `stl` results remain valid; fixing this belongs in the
  planned validation-split rerun.

### Phase 2 — Reference selection (generalizes IMFACT's "NUN Retrieval")
1. `NUNReferenceSelector` — exact IMFACT behavior (nearest unlike neighbor by raw
   distance). Implement first; this is the regression baseline.
2. `CompositeReferenceSelector` **(favored — prioritize this one)** — per component
   slot, search the full target-class candidate pool for whichever instance's matched
   component minimizes the matching cost; return a per-component donor list instead
   of one whole reference series. Requires `Matcher` (Phase 3) to already exist, since
   the composite search needs per-component cost — implement `HungarianMatcher`
   before finishing this class.
3. `BarycenterReferenceSelector` — DTW-barycenter (or simple average) over k-NUN
   components into a synthetic prototype.
4. `TypicalityReferenceSelector` — pick by class density (`sklearn.neighbors.LocalOutlierFactor`
   or `IsolationForest`) rather than distance to `x`.
- Do **not** implement a generative reference selector this cycle — it's explicitly
  flagged as a later-stage idea, higher risk, lower priority.

- **Acceptance:** all four selectors satisfy the `ReferenceSelector` contract;
  `CompositeReferenceSelector` has a unit test proving it can select components from
  *different* donor series for the same query (i.e., it is not silently degenerating
  into single-NUN).

**Status: `"nun"`, `"hybrid"`, and `"composite"` built inside `CoDecPipeline` (`codec.py`); Barycenter / Typicality / generative selectors not built.**
`references.py` was removed and folded into `CoDecPipeline._rank_donors`,
`_slots`, `_composite_slots`, and `_references`. Under the 5-seed SimpleCNN
ablation (8 datasets excluding Heartbeat, `k=5`, `max_iter=25`):
- **NUN (`hungarian_matching`)**: **98.8% ± 0.2%** validity, nd 0.159, 4.3 components.
- **`hybrid` (beyond-plan IMFACT-inspired distance + margin ranking)**:
  **99.6% ± 0.1%** validity, nd 0.160, 4.2 components (+0.8 validity pts over NUN,
  needs classifier passes over the donor pool).
- **`composite`**: **78.1% ± 1.5%** validity (`composite_l2`: 60.1%) — the weakest
  stack because a single stitched donor has no fallback if it fails to flip.
  `codec_cf` keeps `"composite"` as its default argument for backward
  compatibility, but `"nun"` or `"hybrid"` should be preferred.

### Phase 3 — Matching (generalizes IMFACT's implicit index alignment)
1. `IndexMatcher` — naive fallback, pairs `query[i]` with `ref[i]`.
2. `HungarianMatcher` **(prioritize)** — build cost matrix `C[i, j]` from a
   configurable cost function (dominant-frequency distance, spectral similarity,
   energy difference — make this pluggable, not hardcoded), solve with
   `scipy.optimize.linear_sum_assignment`. Must handle `len(query) != len(ref)` by
   padding the smaller side with a high-cost dummy row/column.

- **Acceptance:** unit test with a hand-constructed cost matrix where the optimal
  assignment is known; `HungarianMatcher` recovers it. Property test: matching is
  invariant to shuffling `ref_components`' order (i.e., it's actually solving an
  assignment problem, not accidentally relying on input order).

**Status: built as `match()` in `matching.py` with 4 cost functions.**
Both `"index"` and `"hungarian"` modes are implemented via one `match()` function
supporting `"dominant_frequency"`, `"energy"`, `"spectral_similarity"`, and the
beyond-plan proximity-aware `"l2_distance"`. In the 5-seed SimpleCNN ablation,
Hungarian matching (`hungarian_matching`, 98.8% validity, 4.3 components) cleanly
beats index matching (`index_swapping`, 88.9% validity, 6.1 components).
`hungarian_l2` gets slightly lower distance (0.146 vs. 0.159) at the cost of
validity (89.5% vs. 98.8%). No automated unit/property tests exist (see §7).

### Phase 4 — Perturbation + component selection + search loop
1. `ReplacePerturber` (direct substitution) — implement first, matches IMFACT.
2. `InterpolatePerturber` (gradual, step-parameterized) — for corner-case detection;
   flag as computationally heavier.
3. `MultiReferencePerturber` — blend across k references' matched components.
4. `component_selection.py`: strategy for choosing which component(s) to try each
   iteration, and how to **widen** the set on retry (this is the "retry loop" from
   the CoDec Approach figure — mirrors IMFACT's `query f(x^(s)); class flips?` loop,
   generalized to: on failure, either grow the substituted-component set or advance
   to the next candidate reference, up to `max_iter`).
5. Wire all of the above into `CoDecPipeline.run()`.

- **Acceptance:** end-to-end run on CBF with `EMDDecomposer` + `NUNReferenceSelector`
  + `HungarianMatcher` + `ReplacePerturber` reproduces IMFACT's published behavior
  (same or better validity rate on a held-out sample) — this is the critical
  regression checkpoint proving the generalized framework hasn't regressed the
  original method.

**Status: folded into `CoDecPipeline.run()` (`codec.py`) with 4 search schedules; `MultiReferencePerturber` not built.**
`perturbation.py` and the separate `component_selection.py` were replaced by one
unified query loop in `CoDecPipeline.run()` driven by four small schedule
generators yielding `{slot_index: blend_weight}` per classifier query:
- `_discrete`: add one component per step at blend weight `blend` (`1.0` for
  `perturbation="replace"`, `interpolate_step` for `"interpolate"`).
- `_graduated`: distance-scaled gradual interpolation across unlocked slots.
  Yields the closest counterfactuals (nd **0.107** vs. 0.159 for `hungarian_matching`),
  but loses 32 points of validity (66.5%) under the shared `max_iter=25` budget.
- `_coarse_to_fine`: tests each newly added slot along `escalation_levels`
  `(0.25, 0.5, 0.75, 1.0)` before committing; nd 0.112, 72.2% validity at
  `max_iter=25`.
- `_single_feature` (beyond-plan multivariate schedule): runs discrete widening
  one channel at a time, channels ordered by `channel_score` (`"variance"` or
  `"distance"`). On 61-channel Heartbeat (~300 component slots vs. `max_iter=25`),
  `single_feature_variance` was the only fixed schedule that made progress
  (20% validity on SimpleCNN, 28% on TCN vs. ≤2% for standard NUN configs) until
  attribution-guided component ordering (`ig` / `occlusion`, Phase 7 below) lifted
  Heartbeat validity to **55.7%–96.0%** within the same `max_iter=25` budget.

`MultiReferencePerturber` remains unbuilt (deferred), and folding the
`attribution_pilot.py` ordering hook directly into `CoDecPipeline` is pending.

### Phase 5 — Evaluation harness
1. `metrics.py`: proximity (distance to original), plausibility (e.g., local outlier
   score against the target class), **sparsity computed as count of components
   changed, not raw time points changed** — this was an explicit reviewer-driven
   correction, do not regress to point-level sparsity.
2. `baselines.py`: thin wrappers around a small, well-justified subset of existing
   time-series CF methods (not an exhaustive table — pick recent, citable baselines;
   confirm the exact list with the team before hardcoding it).
3. `run_archive.py`: runs a given CoDec config across all 128 UCR + 30 UEA datasets,
   writes per-dataset results to disk, resumable (don't recompute finished datasets).

- **Acceptance:** `run_archive.py --config configs/default.yaml --dry-run` enumerates
  all 158 datasets without error; a real run on the 5 spotlight datasets completes
  and produces a results table with all metrics populated (no NaNs from silent
  failures).

**Status: rigorous 5-seed protocol built across 9 datasets and 6 baselines; no 158-dataset `run_archive.py`.**
- **Protocol (`experiments/common.py`):** 5 seeds (13–17), 250 class-balanced test
  queries per run (all 72/205 on Cricket/Heartbeat), unfiltered by classifier
  correctness, target = 2nd most likely class, shared class-balanced train donor
  pool (`--max-search-samples 500`), proximity/sparsity/realism averaged over
  **valid** counterfactuals only.
- **Metrics:** ablation tracks `n_components_changed` (`component_sparsity=True`);
  baseline comparison uses `cfts.metrics.evaluate_counterfactual` (point-level
  unchanged fraction, L2/normalized distance, range validity, autocorrelation,
  temporal consistency) and `composite_score`.
- **Baselines (`experiments/compare_ucr.py`):** 6 methods — Native Guide,
  Wachter, Glacier, CoMTE, TSEvo, and `tscf` — compared against all 8
  `codec_<decomposer>` variants + `codec_best` (15 methods total).
- **Classifiers & `loss_sweep.py`:** Fixed PyTorch's `CrossEntropyLoss(weight=w,
  label_smoothing=0.1)` bug (which pulled all ECG5000 classes toward the rarest
  class 4) via `TrainLoss`. Evaluated all 9 datasets × 5 seeds across SimpleCNN
  (ablation + baselines), TCN (ablation + baselines), **DisjointCNN
  (`disjointcnn_std_bs32`, 45/45 ablation + 45/45 baselines with 0 errors after
  fixing `cf_glacier` OOM via `torch.no_grad()` + batched inference)**, and
  MiniRocket (ablation only; no input gradient).
- **Clean single-threaded timing benchmark (`OMP_NUM_THREADS=1`, serialized, idle GPU 1):**
  Earlier 5-seed SimpleCNN/TCN runtimes were inflated by shared-machine load and
  unbounded BLAS threads. [`experiments/benchmark_timing.py`](../experiments/benchmark_timing.py)
  resolved this via serialized single-threaded timing: fast decomposers
  (`fourier`, `changepoint`, `wavelet`, `shapelet`, `eigen`) take `1.17–9.76 ms/series`
  (`max_recon_err <= 1.91e-06`), and fast end-to-end CoDec variants run in
  **19–56 ms/query** on SimpleCNN (`330` queries/method, `0` errors) and DisjointCNN
  (`45/45` runs, `0` errors) — **6.5×–227× faster** than optimization baselines.
- **Git-tracked results archive:** Consolidated tables and 9 figures live in
  [`../results/README.md`](../results/README.md) and [`../results/figures/`](../results/figures/)
  ([`make_results_figures.py`](../experiments/make_results_figures.py)).
- **Archive runner:** `run_archive.py` over all 158 UCR+UEA datasets remains unbuilt.

### Phase 6 — Decomposition-heuristic experiments
Run the actual empirical validation of the heuristic table: for each spotlight
dataset, run CoDec with (a) the heuristic-recommended decomposition and (b) at least
one mismatched decomposition, and confirm the recommended one wins on
validity/plausibility/sparsity. This is the experiment that justifies the "Choosing a
Decomposition" slide with data rather than just intuition.

- **Acceptance:** a results table/plot showing recommended-vs-mismatched decomposition
  performance per spotlight dataset, saved to `experiments/results/`.

**Status: expanded to 4 classifiers (33 informative tasks) + strict LODO meta-selector (`meta_selector.py`, `evaluate_meta_selector.py`).**
Key empirical findings (superseding the initial intuitive heuristic table and the
legacy 1-run notes):
- **Default decomposer (`eigen` / SSA):** Highest overall win rate across
  SimpleCNN (0.23), TCN (0.25), MiniRocket (0.25), and DisjointCNN (0.165, closely
  tied with `changepoint` at 0.158 / 2.8 wins); wins CBF, FordA, Yoga,
  and TwoPatterns in **5/5 runs** under SimpleCNN/TCN/MiniRocket and leads FordA
  & TwoPatterns on DisjointCNN.
- **Long, trend-free / periodic series:** Localised decomposers (`shapelet`,
  `changepoint`) lead on FaultDetectionA (`shapelet` 5/5 under SimpleCNN &
  MiniRocket; `wavelet` under DisjointCNN) and FruitFlies (`shapelet` on
  SimpleCNN & DisjointCNN; `changepoint` on TCN & MiniRocket), and preserve the
  most exact unchanged points (~29–37% vs. ≤6% across datasets).
- **Classifier fix on ECG5000:** Fixing `TrainLoss` raised ECG5000 validity
  from 62–64% (old SimpleCNN) to **96–97%** (new SimpleCNN) and 93–100%
  (MiniRocket); `wavelet` / `changepoint` / `eigen` compete closely on spiky data.
- **Meta-selector (LODO across 33 informative tasks):** Within-dataset query
  characteristics are weak (`|ρ| ≤ 0.16`), confirming decomposer selection is a
  dataset-level decision. Under strict Leave-One-Dataset-Out CV
  (`evaluate_meta_selector.py`), `eigen` already sets a strong utility ceiling
  (`0.8476` mean utility, `0.9636` validity), `ExtraTrees(d=3)` nearly matches it
  (`0.8471` utility, `0.9644` validity), and `Ridge(a=10)` closes **+15.3%** of
  the win-rate gap over `always eigen` (`0.2539` vs. `0.2435`) with the highest
  top-1 (**54.5%**) and top-2 (**66.7%**) dataset-winner accuracy. `meta_selector.py`
  also flags high-channel series (`C > 15`) to avoid standard 25-step discrete NUN search.

### Phase 7 (Extended) — Attribution-guided component ordering & changed-component tracking
Because every CoDec decomposer satisfies exact additive reconstruction
($x_{\text{ref}} - x = \sum_s \Delta_s$), path-integrated gradients
$A_{\text{IG}}(s) = \langle \overline{\nabla M}, \Delta_s \rangle$ and black-box
single-component occlusion $A_{\text{occ}}(s) = M(x + \Delta_s) - M(x)$ assign
additive or direct importance scores to each candidate slot without leaving the
donor-swap family.

**Status: prototype complete across all 27/27 tasks (9 datasets × 3 classifiers: SimpleCNN, TCN, DisjointCNN) in `experiments/attribution_pilot.py`; integration into `codec.py` pending.**
- Replacing CoDec's ascending cost ordering (`cost`) with `ig` or black-box
  `occlusion` lifts validity from **0.880 → 0.959** / **0.955**, halves edited
  components (**4.75 → 2.16**), reduces search steps (**5.30 → 3.22**), and
  raises unchanged-point sparsity (**17.5% → 25.9%**).
- Breaks open the 61-channel Heartbeat bottleneck at `max_iter=25`: validity jumps
  from **0.014 → 0.557** (`SimpleCNN`), **0.012 → 0.810** (`TCN`), and
  **0.437 → 0.960** (`DisjointCNN`).
- Changed-component logging (`attribution_pilot_component_changes.csv`) explains
  the gain: `cost` disproportionately swaps lowest-frequency/first components
  (`band_1_low` 97.9%, wavelet `approx` 96.2%, SSA `mode_1` 95.1%, quantile
  `trend` 94.0%), whereas `ig` shifts edits toward class-discriminative modes
  (`imf_1`, `band_4_high`, `d1`, `residual`, `remainder`).

---

## 4. Initial milestone checklist (priority order)

These map directly to the agreed next steps — treat them as the sprint backlog, in
this order:

1. **Draft the Hungarian-matching implementation** (Phase 3, `HungarianMatcher`) —
   unblocks the composite reference selector.
2. **Prototype the composite reference-selection module** (Phase 2,
   `CompositeReferenceSelector`) — the favored arbitrary-NUN generalization.
3. **Stand up the full UCR + UEA archive evaluation pipeline** (Phase 0 + Phase 5's
   `run_archive.py`) — doesn't need every decomposer finished, just needs to run
   end-to-end on at least the EMD baseline across the full archive.
4. **Finalize the small, well-justified baseline CF algorithm subset** (Phase 5,
   `baselines.py`) — this is a decision item as much as a coding task; needs team
   input on which methods to cite/wrap, don't pick unilaterally.

**Status:** 1 done, 2 done, 3 not done (9 benchmark datasets only; full 158-dataset archive
never attempted), 4 done (resolved pragmatically with 6 baselines in `compare_ucr.py`;
team sign-off still open — see §8).

---

## 5. Config schema (sketch)

Every experiment run should be fully specified by one YAML file, so results are
reproducible and diffable:

```yaml
# experiments/configs/default.yaml
dataset: CBF
decomposition:
  method: emd            # emd | wavelet | fourier_stl | eigen | shapelet | changepoint | quantile
reference_selection:
  strategy: composite     # nun | composite | barycenter | typicality
  k: 5
matching:
  method: hungarian        # hungarian | index
  cost_fn: dominant_frequency  # dominant_frequency | spectral_similarity | energy
perturbation:
  method: replace           # replace | interpolate | multi_reference
search:
  max_iter: 20
  widen_on_failure: true
classifier:
  name: rocket               # any aeon/sktime classifier, treated strictly black-box
```

**Status: not built.** No YAML config file or loader exists. Experiment scripts
use `argparse` CLI flags (`--dataset`, `--seed`, `--n-samples`,
`--max-search-samples`, `--k`, `--max-iter`, `--model`, `--loss`,
`--standardize`, `--train-batch-size`, `--train-epochs`, `--configs`/`--methods`,
`--codec-config`), `CODEC_CONFIGS` in `decomposition_compare_ucr.py`, and
[`experiments/loss_configs.json`](../experiments/loss_configs.json). Seven
classifier architectures are wired into `common.build_model()` (`simplecnn`,
`resnet`, `inception`, `minirocket`, `disjointcnn`, `litemv`, `tcn`).

---

## 6. Suggested dependencies

- `aeon` (UCR/UEA dataset loaders, baseline classifiers, some existing CF/XAI tooling)
- `PyEMD` — EMD/IMF decomposition
- `PyWavelets` — wavelet decomposition
- `statsmodels` — STL, potentially state-space models
- `scipy` — `optimize.linear_sum_assignment` (Hungarian), `signal.stft`, `fft`
- `scikit-learn` — PCA, `LocalOutlierFactor`, `IsolationForest`
- `ruptures` — changepoint segmentation
- `numpy` — everywhere

Pin versions in `pyproject.toml`; this is a research codebase but should still be
reproducible.

**Status: updated — `PyEMD` was wrong and `ruptures` was dropped.**
- `emd` (`emd.sift.sift`), **not** `PyEMD`/`emd-signal`, is pinned in
  [`cfts/cf_codec/requirements.txt`](../requirements.txt) with an explicit warning.
- `ruptures` is **no longer a dependency** (`ChangepointDecomposer` now uses
  pure-NumPy `binary_segmentation`).
- `cfts/cf_codec/requirements.txt` pins core (`numpy`, `scipy`, `torch`, `emd`,
  `PyWavelets`, `statsmodels`) and experiment (`aeon`, `scikit-learn`, `pandas`,
  `matplotlib`, `tabulate`) dependencies; baselines in `compare_ucr.py` also
  need `captum` from the root `requirements.txt`.
- `PCA`, `LocalOutlierFactor`, and `IsolationForest` remain unused because
  Barycenter/Typicality reference selectors were never built.

---

## 7. Testing conventions

- Every module under `codec/` gets a matching file under `tests/`.
- Any new `Decomposer`, `ReferenceSelector`, `Matcher`, or `Perturber` must include a
  contract test that checks it satisfies its ABC's documented invariants (not just
  "runs without crashing").
- Regression test against IMFACT behavior (Phase 4's acceptance test) must remain in
  the suite permanently — it's the framework's core non-regression guarantee.

**Status: not built, and the one automated test that did exist was later
removed.** No `tests/` directory was ever created. An initial pass added
`test_codec.py` - a runnable smoke-test script (not a pytest suite) covering
decomposer reconstruction tolerance, Hungarian optimality/shuffle invariance,
composite multi-donor selection, and an end-to-end class flip on synthetic
data - but it was deleted at the user's explicit request once the real
UCR/UEA-backed experiment scripts (`decomposition_compare_ucr.py`,
`compare_ucr.py`) existed and were doing the equivalent verification against
real data instead. **There is currently no automated test coverage for
`cf_codec` at all** - every acceptance claim in this document (contract tests,
the shuffle-invariance property test, the IMFACT-regression check) was instead
verified informally, once, via smoke runs during development. Re-adding
lightweight contract tests under a `tests/` directory (mirroring this
section's original intent) remains a real, open gap if this code is meant to
be maintained long-term rather than as a one-off experiment.

---

## 8. Open decisions & roadmap

Resolved since the original plan:
- ~~Whether `ShapeletDecomposer` and `ChangepointDecomposer`'s non-additive
  reconstruction approximation is acceptable:~~ **Resolved by construction** —
  all 8 decomposers reconstruct exactly (`sum(axis=0)`, `max_recon_err <= 1.91e-06`).
  `shapelet` and `changepoint` partition time points directly, yielding higher
  point-level sparsity (29–37% unchanged vs. ≤6% for transform-based decomposers).
- ~~`Fourier` energy blow-up & `Changepoint` `ruptures` PELT timeout on
  5120-pt FaultDetectionA:~~ **Resolved** via disjoint FFT bands and $O(L)$
  binary segmentation.
- ~~ECG5000 minority-class collapse:~~ **Resolved** via `TrainLoss` (fixing
  PyTorch's weight × label-smoothing bug).
- ~~DisjointCNN CoDec + baseline runs & `cf_glacier` OOM:~~ **Resolved** — fixed
  `cfts/cf_glacier/glacier.py` (`torch.no_grad()` + chunked prediction) and
  completed all **45/45** DisjointCNN ablation and **45/45** baseline runs (`0` errors).
- ~~Clean single-threaded timing benchmark (`OMP_NUM_THREADS=1`):~~ **Resolved**
  via serialized GPU 1 runs in `benchmark_timing.py` across all 8 decomposers,
  SimpleCNN (`330` queries/method), and 5-seed DisjointCNN.
- ~~61-channel Heartbeat `max_iter=25` failure mode:~~ **Substantially resolved**
  via attribution-guided component ordering (`ig` / `occlusion`, lifting Heartbeat
  validity from 1.4%–43.7% to **55.7%–96.0%**, plus `C > 15` selector guard in `meta_selector.py`).
- ~~Git hygiene & tracked result artifacts:~~ **Resolved** via `.gitignore`,
  `results/README.md`, and 9 figures in `results/figures/`.

Still open — current implementation & paper-prep goals:
1. **Fold attribution-guided component ordering into `CoDecPipeline` (`codec.py`):**
   Expose `component_ordering` (`"cost"` | `"occlusion"` | `"ig"` | `"ig_eff"`)
   directly in the core library (defaulting to gradient-free `"occlusion"` when
   many slots are present or on-demand) and re-run CoDec vs. baselines (`comte`,
   `native_guide`) with it enabled.
2. **Narrow the sparsity-composite gap on standard benchmarks:**
   Combine attribution-guided ordering with localized decompositions (`shapelet`,
   `changepoint`) or refined blending to capture both high validity/proximity
   and point-level sparsity toward `comte` / `native_guide`.
3. **Validation-split selection + `stl` period fix, then final rerun:**
   Move checkpoint early stopping and `loss_sweep.py` selection from test F1 to
   a validation split, and fix `STLDecomposer.estimate_period()` falling back to
   lag 4 on smooth series before the final camera-ready suite.
4. **Larger UCR + UEA sweep:**
   Dataset-level characteristic correlations and the LODO meta-selector are
   currently backed by 9 datasets (33 informative dataset × classifier tasks);
   expand across a broader UCR/UEA subset once goals 1–3 land.
5. **Automated unit & IMFACT-regression tests (`tests/`):**
   Re-add lightweight contract tests for decomposer exactness, `match()`
   optimality/invariance, meta-selector sanity checks, and `CoDecPipeline`
   component-ordering smoke checks.
6. **Team sign-off & manuscript drafting:**
   Confirm the 6-baseline subset (`native_guide`, `wachter`, `glacier`, `comte`,
   `tsevo`, `tscf`) and assemble the paper draft from `results/README.md` and
   `results/figures/`.
