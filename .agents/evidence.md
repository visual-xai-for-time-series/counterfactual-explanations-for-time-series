# Evidence: Counterfactual Explanation Algorithms for Time Series (cfts)

- **Spec**: [`.agents/spec.md`](spec.md) (`v0.2`)
- **Tasks**: [`.agents/tasks.md`](tasks.md)
- **Status**: In progress
- **Updated**: `2026-12-17`

---

## Before merge

### Spec Packet & Rules (`AC-1`)
- [x] `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`, `.agents/AGENTS.md`, `.agents/agent.md -> AGENTS.md`, and `.agents/rules/AGENTS.md -> ../AGENTS.md` exist and align with [`README.md`](../README.md).

### Fast Import & Unit/Smoke Checks (`AC-2`)
- [ ] `.venv/bin/python -c "import cfts; assert cfts.__version__ == '0.1.7'; print(cfts.__version__, len(cfts.COUNTERFACTUAL_ALGORITHMS))"` succeeds (`0.1.7`, `35` algorithms registered).
- [ ] All 4 test functions in [`cfts/metrics/test_metrics.py`](../cfts/metrics/test_metrics.py) (`test_basic_metrics`, `test_evaluator`, `test_edge_cases`, `test_dtw_comparison_utility`) pass without errors.
- [ ] [`cfts/cf_mg_cf/test_stumpy_mg_cf.py`](../cfts/cf_mg_cf/test_stumpy_mg_cf.py) runs and exits `0`.

### Packaging Build Check (`AC-3`)
- [ ] `.venv/bin/python -m build --no-isolation --outdir /tmp/cfts-build-check` builds both `.tar.gz` sdist and `.whl` wheel without errors.
- [ ] Archive listings are audited against lean PyPI invariants (no `examples/`, `models/`, `data/`, or `**/external/`; any dirty-tree inclusions such as `cf_codec` or `MANIFEST.IN` artifacts are explicitly documented).

### Documentation & Hygiene (`AC-4`)
- [ ] [`README.md`](../README.md) reviewed and synchronized with codebase layout and reported counts.
- [ ] `git status -sb` confirms no unintended edits to protected paths (`cfts/cf_codec/`, `models/`, `data/`, `**/external/`) and no stray `dist/`, `build/`, or `*.egg-info/` artifacts.

---

## Recorded runs

| Date | Task | Command | Result / Key Metrics | Artifacts | Status |
|---|---|---|---|---|---|
| `2026-12-17` | `Spec Init` | `ls -la spec.md tasks.md evidence.md AGENTS.md agent.md && readlink agent.md && git status -sb` | Verified all 5 files present, `agent.md -> AGENTS.md` symlink, `README.md` synced, protected paths untouched | `.agents/spec.md`, `.agents/tasks.md`, `.agents/evidence.md`, `.agents/AGENTS.md`, `.agents/agent.md` | `done` |
| `2026-12-17` | `Spec Relocate` | `ls -la .agents .agents/rules && readlink .agents/agent.md .agents/rules/AGENTS.md && git status -sb` | Relocated spec packet and agent rules into `.agents/`; verified `.agents/agent.md -> AGENTS.md`, `.agents/rules/AGENTS.md -> ../AGENTS.md`, `README.md` synced, and clean root | [`.agents/spec.md`](spec.md), [`.agents/tasks.md`](tasks.md), [`.agents/evidence.md`](evidence.md), [`.agents/AGENTS.md`](AGENTS.md), [`.agents/agent.md`](agent.md), [`.agents/rules/AGENTS.md`](rules/AGENTS.md) | `done` |

---

## Rollout & Reproducibility

### Setup & Configuration
- Use the existing local virtual environment `.venv/bin/python` (Python `3.12.3`) or install from source with `pip install -r requirements.txt` / `pip install -e .`.
- Install optional feature extras as needed from `pyproject.toml`: `dtw`, `proximity`, `imfact`, `fft`, `mascots`, `examples`, or `all`.

### Reset / Rollback
- Clean temporary packaging outputs with `rm -rf dist/ build/ *.egg-info /tmp/cfts-build-check`.
- Never delete `models/`, `data/`, or `cfts/cf_codec/` during cleanup.
