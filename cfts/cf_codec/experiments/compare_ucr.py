"""CoDec vs. counterfactual baselines on the same fixed query subset and the
same train donor pool (see ``common.py``).

CoDec runs once per decomposition (``codec_<decomposer>``, the
``DECOMPOSITION_CONFIGS`` of the ablation, all on the NUN + Hungarian stack)
and once as ``codec_best``: the highest ``composite_score`` row of
``results/<dataset>_codec_ablation[_<model>]/seed<seed>/summary.csv`` (run
``decomposition_compare_ucr.py`` first) unless ``--codec-config`` is given.

Baselines (iteration budgets bounded for tractability, so these are not
necessarily each method's best achievable numbers):

- ``native_guide``  Delaney, Greene & Keane (2021) - NUN window transplant
- ``wachter``       Wachter, Mittelstadt & Russell (2017) - gradient-based
- ``glacier``       Wang et al. (2024) - gradient-based, locally constrained
- ``comte``         Ates et al. (2021) - distractor segment swaps
- ``tsevo``         Höllig, Kulbach & Thoma (2022) - NSGA-II
- ``tscf``          this repository's own gradient-based baseline (``cf_tscf``)

Usage:
    python compare_ucr.py --dataset CBF
    python compare_ucr.py --dataset FordA --methods codec_best,native_guide --codec-config hungarian_matching
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

import common
from cfts.cf_codec.codec import codec_cf
from cfts.cf_comte.comte import comte_cf
from cfts.cf_glacier.glacier import glacier_cf
from cfts.cf_native_guide.native_guide import native_guide_uni_cf
from cfts.cf_tscf.tscf import tscf_cf
from cfts.cf_tsevo.tsevo import tsevo_cf
from cfts.cf_wachter.wachter import wachter_gradient_cf
from decomposition_compare_ucr import CODEC_CONFIGS, CONFIG_COLORS, DECOMPOSITION_CONFIGS

BASELINES = {
    "native_guide": lambda s, m, t, d: native_guide_uni_cf(sample=s, model=m, target_class=t, dataset=d),
    "wachter": lambda s, m, t, d: wachter_gradient_cf(sample=s, dataset=d, model=m, target_class=t, max_cfs=400,
                                                      distance="euclidean", verbose=False),
    "glacier": lambda s, m, t, d: glacier_cf(sample=s, dataset=d, model=m, target_class=t, max_iterations=500),
    "comte": lambda s, m, t, d: comte_cf(sample=s, dataset=d, model=m, target_class=t, n_segments=10,
                                         num_distractors=2, verbose=False),
    "tsevo": lambda s, m, t, d: tsevo_cf(sample=s, dataset=d, model=m, target_class=t, population_size=20,
                                         generations=30, verbose=False),
    "tscf": lambda s, m, t, d: tscf_cf(sample=s, dataset=d, model=m, target_class=t, max_iterations=500, verbose=False),
}
CODEC_METHODS = {f"codec_{d}": config for d, config in DECOMPOSITION_CONFIGS.items()}
METHOD_ORDER = ["codec_best", *CODEC_METHODS, *BASELINES]
METHOD_COLORS = {
    "codec_best": "#e63946", **{m: CONFIG_COLORS[c] for m, c in CODEC_METHODS.items()},
    **dict(zip(BASELINES, ["#1d3557", "#ff7f11", "#2a9d8f", "#9b5de5", "#ffb703", "#06d6a0"])),
}


def best_codec_config(dataset: str, tag: str, seed: int) -> str:
    path = os.path.join(common.results_dir(dataset, "codec_ablation", tag, seed), "summary.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"No ablation results at {path}; run decomposition_compare_ucr.py with the same "
                                f"--seed and classifier options first, or pass --codec-config.")
    summary = pd.read_csv(path)
    return str(summary.loc[summary["composite_score"].idxmax(), "config"])


def main():
    parser = argparse.ArgumentParser(description="Compare CoDec's best config against CF baselines on one dataset.")
    common.add_common_args(parser, n_samples=250)
    parser.add_argument("--methods", default=None, help=f"Comma-separated subset of {METHOD_ORDER}")
    parser.add_argument("--codec-config", default=None, help="Use this CoDec config instead of the ablation's best")
    args = parser.parse_args()
    methods = args.methods.split(",") if args.methods else METHOD_ORDER
    unknown = set(methods) - set(METHOD_ORDER)
    if unknown:
        raise ValueError(f"Unknown methods {sorted(unknown)}. Available: {METHOD_ORDER}")

    ctx = common.prepare(args, "baseline_compare")
    config = args.codec_config or best_codec_config(args.dataset, ctx.tag, args.seed)
    print(f"CoDec config: {config} {CODEC_CONFIGS[config]}")

    runners = {name: (lambda f: lambda s, t: f(s, ctx.model, t, ctx.pool))(f) for name, f in BASELINES.items()}
    def codec(cfg):
        return lambda s, t: codec_cf(s, ctx.model, target_class=t, dataset=ctx.pool, k=args.k, max_iter=args.max_iter,
                                     return_result=True, **CODEC_CONFIGS[cfg])

    runners["codec_best"] = codec(config)
    runners.update({m: codec(c) for m, c in CODEC_METHODS.items()})
    results = common.run(ctx, {m: runners[m] for m in methods}, key="method")
    results["codec_config"] = config
    summary = common.summarize(results, "method", METHOD_ORDER)
    summary["codec_config"] = config
    common.save(ctx, results, summary, "method", METHOD_COLORS,
                f"{args.dataset} - CoDec ({config}) vs. baselines")


if __name__ == "__main__":
    main()
