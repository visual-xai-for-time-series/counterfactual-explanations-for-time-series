# Spec: Counterfactual Explanation Algorithms for Time Series (cfts)

- **Owner**: `Udo Schlegel`
- **Status**: Active
- **Version**: `v0.2`
- **Updated**: `2026-12-17`

---

## Context

- **Workspace**: Python package repository `counterfactual-explanations-for-time-series` (`cfts/` library, `examples/` scripts and notebooks, root `run_all.py` runner, `pyproject.toml`, `MANIFEST.IN`, `setup.cfg`, `.github/workflows/publish.yml`, and `.agents/` housing the spec packet and repository agent rules).
- **Dependencies & Environment**:
  - Target Python `>=3.9` (local `.venv` runs Python `3.12.3` with `build 1.6.0`, `setuptools 84.0.0`, `wheel 0.48.0`; `pytest` is not currently installed in `.venv`).
  - Core `[project].dependencies` in `pyproject.toml`: `numpy>=1.22`, `scipy>=1.8`, `scikit-learn>=1.1`, `torch>=1.12`, `captum>=0.6`, `tqdm>=4.64`, `stumpy>=1.12`, `pyts>=0.12`.
  - Optional extras in `pyproject.toml`: `dtw` (`dtaidistance`), `proximity` (`tslearn`, `fastdtw`), `imfact` (`emd`), `fft` (`pywavelets`), `mascots` (`sparse`, `numba`), `examples` (`matplotlib`, `seaborn`, `pandas`, `aeon`), and `all`; dev extras in `setup.cfg` (`pytest`, `pytest-cov`, `build`, `twine`, `black`, `isort`).
- **Read-only / External Boundaries**:
  - Untracked/experimental paths (`cfts/cf_codec/`, `models/`, `data/`) and vendored external reference directories (`**/external/`) must not be modified or committed unless explicitly scoped in a future revision of `spec.md`.

---

## Goal

Maintain a clean, reproducible, PyTorch-based counterfactual explanation library (`cfts` `v0.1.7`) for univariate and multivariate time series classification:

1. **Counterfactual Algorithm Suite**: Provide modular implementations under `cfts/cf_<name>/` adhering to the canonical `CFMethod` contract (`cfts/cf__abstract/abstract.py`) and documented in `REFERENCES.md`.
2. **Evaluation Metrics Suite**: Provide comprehensive counterfactual evaluation across six dimensions (`validity`, `proximity`, `sparsity`, `realism`, `diversity`, `stability`) and `CounterfactualEvaluator` under `cfts/metrics/`.
3. **Lean PyPI Packaging & Reproducibility**: Keep the PyPI package (`counterfactuals-for-time-series`) scoped to `cfts*` with minimal core dependencies while keeping source-checkout examples (`examples/`, `run_all.py`) and `README.md` synchronized.
4. **Disciplined Verification**: Gate changes on fast import/unit/smoke checks and packaging build audits logged factually in `.agents/evidence.md`.

---

## Architecture / Schema

- **Package Layout (`cfts/`)**:
  - `cfts/__init__.py` (`__version__ = "0.1.7"`) exports `COUNTERFACTUAL_ALGORITHMS` (35 entries including `cf__abstract`, plus `metrics` in `__all__`).
  - `cfts/cf_imfact/` exists on disk with optional `emd` dependency (`[project.optional-dependencies].imfact`).
  - `cfts/cf_codec` is optionally `try`-imported in `cfts/__init__.py` (degrades gracefully to `None` when absent).
  - `cfts/metrics/` houses `validity.py`, `proximity.py`, `sparsity.py`, `realism.py`, `diversity.py`, `stability.py`, and evaluator/benchmark utilities, with optional proximity backends (`dtaidistance`, `tslearn`, `fastdtw`) imported lazily.
- **Canonical `CFMethod` Contract (`cfts/cf__abstract/abstract.py`)**:
  - Each algorithm lives in `cfts/cf_<name>/<name>.py` and exposes `<name>_cf(sample, model, target_class=None, dataset=None, **kwargs) -> Tuple[np.ndarray, np.ndarray]`.
  - `sample` accepts 1-D `(L,)`, `(C, L)`, or `(L, C)` arrays; `model` accepts `(B, C, L)` tensors and returns `(B, num_classes)` logits or probabilities.
  - Returns `(counterfactual, scores)` where `counterfactual` matches `sample`'s shape/orientation and `scores` has shape `(num_classes,)`.
  - Shared tensor conversion, shape normalization, batched inference, and dataset subsampling helpers are imported from `cfts.cf__abstract.abstract` rather than duplicated.
  - New methods must be registered in `cfts/__init__.py` (imports, `__all__`, `COUNTERFACTUAL_ALGORITHMS`), `REFERENCES.md`, and `README.md`.
- **Packaging Contract**:
  - `pyproject.toml` configures `setuptools` discovery (`include = ["cfts*"]`) and `include-package-data = true`.
  - `MANIFEST.IN` and `.github/workflows/publish.yml` (`python -m build` -> PyPI trusted publishing) govern release artifacts; PyPI wheels/sdists must remain lean (`cfts*` only, without bundling `examples/`, `models/`, `data/`, or `**/external/`).

---

## Plan

1. **Baseline Fast Import & Smoke Verification (`T1`)**: Verify `cfts` import, metrics tests (`cfts/metrics/test_metrics.py`), and MG-CF STUMPY smoke check (`cfts/cf_mg_cf/test_stumpy_mg_cf.py`) using `.venv/bin/python` and log factual results in `.agents/evidence.md`.
2. **Baseline Packaging Build Audit (`T2`)**: Build sdist and wheel into `/tmp/cfts-build-check`, audit archive contents against lean PyPI invariants, clean temporary build outputs, and log findings in `.agents/evidence.md`.

---

## Out of scope

- Refactoring existing counterfactual algorithm implementations or changing default hyperparameters without an explicit `spec.md` revision.
- Running multi-hour full benchmark sweeps (`examples/example_metrics_evaluation.py` ~3.5h, root `run_all.py`) during routine task verification.
- Modifying or committing `cfts/cf_codec/`, `models/`, `data/`, or `**/external/`.
- Adding mandatory runtime dependencies to `[project].dependencies` in `pyproject.toml` without updating `spec.md` first.

---

## Acceptance

- **AC-1 (Spec Packet & Agent Rules)**: `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`, `.agents/AGENTS.md`, `.agents/agent.md -> AGENTS.md`, and `.agents/rules/AGENTS.md -> ../AGENTS.md` exist and align with `README.md`.
- **AC-2 (Fast Import & Smoke Checks)**: `.venv/bin/python` imports `cfts` (`0.1.7`), all 4 test functions in `cfts/metrics/test_metrics.py` pass without assertion errors, and `cfts/cf_mg_cf/test_stumpy_mg_cf.py` exits `0`.
- **AC-3 (Lean Packaging Build Check)**: `.venv/bin/python -m build --no-isolation --outdir /tmp/cfts-build-check` builds both `.tar.gz` and `.whl`, and archive contents are audited against the lean PyPI invariant (no `examples/`, `models/`, `data/`, or `**/external/`; any dirty-tree inclusions such as untracked `cf_codec` or `MANIFEST.IN` rules like `models/*.pth` are explicitly flagged).
- **AC-4 (Factual Evidence & Clean Hygiene)**: All verification runs are logged in `.agents/evidence.md`, `## Before merge` items are checked `[x]` only after passing runs, `README.md` is synchronized, and no stray `dist/`, `build/`, or `*.egg-info/` artifacts remain in the working tree.

---

## Evidence

See [`tasks.md`](tasks.md) for the ordered task packet and [`evidence.md`](evidence.md) for the pre-merge checklist, recorded runs, and reproducibility log.

---

## Changelog

- **v0.1 (`2026-12-17`)**: Initial living baseline specification created for `cfts` `v0.1.7`.
- **v0.2 (`2026-12-17`)**: Relocated spec packet and agent rules into `.agents/` (`.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`, `.agents/AGENTS.md`, `.agents/agent.md`) and added `.agents/rules/AGENTS.md -> ../AGENTS.md` for automatic rule discovery.
