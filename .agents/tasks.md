# Tasks: Counterfactual Explanation Algorithms for Time Series (cfts)

- **Spec**: [`.agents/spec.md`](spec.md) (`v0.2`)
- **Evidence**: [`.agents/evidence.md`](evidence.md)
- **Updated**: `2026-12-17`

## Status Summary

| ID | Task | Status | Depends on |
|---|---|---|---|
| `T1` | Run baseline import and fast smoke/unit checks | `pending` | — |
| `T2` | Audit sdist and wheel packaging build | `pending` | `T1` |

---

## T1: Run baseline import and fast smoke/unit checks
- **Status**: `pending`
- **Depends on**: —
- **Files**: `cfts/__init__.py`, `cfts/metrics/test_metrics.py`, `cfts/cf_mg_cf/test_stumpy_mg_cf.py`, `.agents/evidence.md`
- **Done when**: `cfts` imports cleanly (`0.1.7`), all 4 test functions in `cfts/metrics/test_metrics.py` pass with zero failures, `cfts/cf_mg_cf/test_stumpy_mg_cf.py` exits `0`, and results are logged in `.agents/evidence.md`.
- **Run**: `.venv/bin/python -c "import cfts; assert cfts.__version__ == '0.1.7'; print(cfts.__version__, len(cfts.COUNTERFACTUAL_ALGORITHMS))" && .venv/bin/python -c "from cfts.metrics import test_metrics as m; m.test_basic_metrics(); m.test_evaluator(); m.test_edge_cases(); m.test_dtw_comparison_utility()" && .venv/bin/python cfts/cf_mg_cf/test_stumpy_mg_cf.py`

## T2: Audit sdist and wheel packaging build
- **Status**: `pending`
- **Depends on**: `T1`
- **Files**: `pyproject.toml`, `MANIFEST.IN`, `setup.cfg`, `.agents/evidence.md`
- **Done when**: `.venv/bin/python -m build --no-isolation --outdir /tmp/cfts-build-check` produces both `.tar.gz` and `.whl`, archive listings are audited against lean PyPI distribution invariants (flagging any unwanted files such as `models/*.pth` from `MANIFEST.IN` or untracked `cfts/cf_codec/`), temporary build outputs and `*.egg-info` are removed, and factual findings are logged in `.agents/evidence.md`.
- **Run**: `rm -rf /tmp/cfts-build-check && .venv/bin/python -m build --no-isolation --outdir /tmp/cfts-build-check && .venv/bin/python -c "import glob, tarfile, zipfile; sdist=glob.glob('/tmp/cfts-build-check/*.tar.gz')[0]; whl=glob.glob('/tmp/cfts-build-check/*.whl')[0]; s=tarfile.open(sdist).getnames(); w=zipfile.ZipFile(whl).namelist(); print('SDIST:', len(s), 'WHEEL:', len(w)); bad=[p for p in s+w if any(k in p for k in ('examples/','models/','data/','external/','cf_codec'))]; print('FLAGGED:', len(bad), bad[:20])" && rm -rf /tmp/cfts-build-check *.egg-info`

---

## Not allowed

- **Keep PyPI distribution lean**: Package only `cfts*`; keep `[project].dependencies` in `pyproject.toml` minimal; never bundle `examples/`, `models/`, `data/`, or `**/external/` into PyPI releases.
- **Enforce `CFMethod` contract & registration**: Every counterfactual method must conform to `CFMethod` in `cfts/cf__abstract/abstract.py`, reuse its shared helpers, and be registered in `cfts/__init__.py` (imports, `__all__`, `COUNTERFACTUAL_ALGORITHMS`), `REFERENCES.md`, and `README.md`.
- **Protect untracked/experimental & vendored paths**: Leave `cfts/cf_codec/`, `models/`, `data/`, and `**/external/` untouched and uncommitted unless explicitly scoped in `.agents/spec.md`.
- **Enforce `README.md` sync & factual `.agents/evidence.md` logging**: Never mark `.agents/tasks.md` `done` or check `- [x]` in `.agents/evidence.md` without directly observing the verification command pass after the final edit; never extrapolate or invent metrics; keep `README.md` synchronized on every task.
- **Clean build-artifact hygiene**: Never leave stray `dist/`, `build/`, or `*.egg-info/` artifacts in the working tree after packaging checks.
