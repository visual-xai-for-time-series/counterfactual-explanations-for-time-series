# Repository Agent Rules (`AGENTS.md`)

> Always-on workspace rules for AI coding agents working in this repository (`counterfactual-explanations-for-time-series`).

## 1. Spec-Coding Workflow (Mandatory on Every Task)

1. **Read before acting**: Before planning or editing code, read [`.agents/spec.md`](spec.md), [`.agents/tasks.md`](tasks.md), and [`.agents/evidence.md`](evidence.md).
2. **Respect spec boundaries**: Stay strictly within `.agents/spec.md` (`## Goal`, `## Architecture / Schema`, `## Out of scope`, `## Acceptance`) and `.agents/tasks.md` (`## Not allowed`). Never silently add unrequested scope, dependencies, or architectural changes. If requirements, schemas, or acceptance criteria change, update `.agents/spec.md` **first** (bump `Version`, update `Updated`, and append an entry to `## Changelog`).
3. **Synchronize `.agents/tasks.md` continuously**:
   - Mark the active task `in_progress` in **both** the top `## Status Summary` table and its `## T<N>: ...` detail section when starting it.
   - Mark it `done` (or `blocked`) when its verification `Run` command passes after your final edit, updating `Files` if any paths changed.
4. **Record factual proof in `.agents/evidence.md`**:
   - After every test, audit, build, evaluation, or check, append a row to `## Recorded runs` with the exact date, task ID, command, observed metrics/counts, artifact paths, and status.
   - Check off `- [x]` items in `## Before merge` **only** after directly observing the verification command pass after your final edit. Never extrapolate, estimate, or invent metrics.
5. **Keep `README.md` synchronized after every prompt**: Review and update [`README.md`](../README.md) after every prompt/task so capabilities, commands, architecture, layout, and reported metrics stay accurate and consistent with the codebase.

## 2. Hard Repository Invariants

- **Lean PyPI distribution**: Keep PyPI packaging (`pyproject.toml`) scoped to `cfts*` only with minimal core `[project].dependencies`; never bundle `examples/`, `models/`, `data/`, or `**/external/` into PyPI releases.
- **Canonical `CFMethod` contract & registration**: Every counterfactual method must implement the `<name>_cf(sample, model, target_class=None, dataset=None, **kwargs) -> Tuple[np.ndarray, np.ndarray]` contract defined in [`cfts/cf__abstract/abstract.py`](../cfts/cf__abstract/abstract.py), import shared helpers from `cfts.cf__abstract.abstract`, and be registered in [`cfts/__init__.py`](../cfts/__init__.py) (imports, `__all__`, `COUNTERFACTUAL_ALGORITHMS`), [`REFERENCES.md`](../REFERENCES.md), and [`README.md`](../README.md).
- **Protected untracked & vendored paths**: Leave `cfts/cf_codec/`, `models/`, `data/`, and `**/external/` untouched and uncommitted unless explicitly scoped in `.agents/spec.md`.
- **Clean build-artifact hygiene**: Do not leave `dist/`, `build/`, or `*.egg-info/` directories behind after packaging verification.

## 3. Standard Verification Commands

- **Fast import & unit/smoke checks (`T1`)**:
  ```bash
  .venv/bin/python -c "import cfts; assert cfts.__version__ == '0.1.7'; print(cfts.__version__, len(cfts.COUNTERFACTUAL_ALGORITHMS))"
  .venv/bin/python -c "from cfts.metrics import test_metrics as m; m.test_basic_metrics(); m.test_evaluator(); m.test_edge_cases(); m.test_dtw_comparison_utility()"
  .venv/bin/python cfts/cf_mg_cf/test_stumpy_mg_cf.py
  ```
- **Packaging build audit (`T2`)**:
  ```bash
  rm -rf /tmp/cfts-build-check && .venv/bin/python -m build --no-isolation --outdir /tmp/cfts-build-check && .venv/bin/python -c "import glob, tarfile, zipfile; sdist=glob.glob('/tmp/cfts-build-check/*.tar.gz')[0]; whl=glob.glob('/tmp/cfts-build-check/*.whl')[0]; s=tarfile.open(sdist).getnames(); w=zipfile.ZipFile(whl).namelist(); print('SDIST:', len(s), 'WHEEL:', len(w)); bad=[p for p in s+w if any(k in p for k in ('examples/','models/','data/','external/','cf_codec'))]; print('FLAGGED:', len(bad), bad[:20])" && rm -rf /tmp/cfts-build-check *.egg-info
  ```

## 4. Definition of Done

A task is complete **only when**:
1. Its verification `Run` command in `.agents/tasks.md` runs and passes after the final edit;
2. `.agents/tasks.md` status is updated in both `## Status Summary` and the task detail section;
3. `.agents/evidence.md` contains the recorded run row and any newly satisfied checklist items;
4. `.agents/spec.md` remains consistent with the implementation; and
5. [`README.md`](../README.md) has been reviewed and updated to reflect any user-facing changes, with all invariants in `.agents/AGENTS.md` intact.
