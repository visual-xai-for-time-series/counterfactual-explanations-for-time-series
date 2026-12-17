"""CoDec strategy ablation on one dataset: every config in ``CODEC_CONFIGS``
explains the same fixed query subset (see ``common.py`` for the protocol).

Configs, all with ``k`` ranked donors and the same ``max_iter`` budget:

- ``index_swapping``            EMD + NUN + index matching (IMFACT-equivalent)
- ``hungarian_matching``        EMD + NUN + Hungarian matching (dominant frequency)
- ``hungarian_l2``              ... with the proximity-aware ``l2_distance`` matching cost
- ``hybrid_reference``          ... donors ranked by distance and classifier margin
- ``graduated_interpolation``   ... gradual, distance-scaled blending
- ``coarse_to_fine_escalation`` ... blend ladder (0.25 .. 1.0) per component
- ``composite_reference``       EMD + per-component composite donor + Hungarian
- ``composite_l2``              ... with the ``l2_distance`` cost
- ``single_feature_variance`` / ``single_feature_distance``  one channel at a
  time (multivariate datasets only; identical to ``hungarian_matching`` otherwise)
- ``<decomposer>_decomposition``  every other decomposer on the
  ``hungarian_matching`` stack, so ``DECOMPOSITION_CONFIGS`` compares
  decompositions with everything else fixed.

Usage:
    python decomposition_compare_ucr.py --dataset CBF
    python decomposition_compare_ucr.py --dataset FruitFlies --configs hungarian_matching,wavelet_decomposition
"""

from __future__ import annotations

import argparse

import common
from cfts.cf_codec.codec import codec_cf
from cfts.cf_codec.decompositions import DECOMPOSERS

NUN = dict(decomposition="emd", reference_selection="nun", matching="hungarian", cost_fn="dominant_frequency")
COMPOSITE = {**NUN, "reference_selection": "composite"}

CODEC_CONFIGS: dict[str, dict] = {
    "index_swapping": {**NUN, "matching": "index"},
    "hungarian_matching": NUN,
    "hungarian_l2": {**NUN, "cost_fn": "l2_distance"},
    "hybrid_reference": {**NUN, "reference_selection": "hybrid"},
    "graduated_interpolation": {**NUN, "search_strategy": "graduated"},
    "coarse_to_fine_escalation": {**NUN, "search_strategy": "coarse_to_fine"},
    "composite_reference": COMPOSITE,
    "composite_l2": {**COMPOSITE, "cost_fn": "l2_distance"},
    "single_feature_variance": {**NUN, "search_strategy": "single_feature", "channel_score": "variance"},
    "single_feature_distance": {**NUN, "search_strategy": "single_feature", "channel_score": "distance"},
    **{f"{d}_decomposition": {**NUN, "decomposition": d} for d in DECOMPOSERS if d != "emd"},
}
MULTIVARIATE_ONLY = {"single_feature_variance", "single_feature_distance"}

# decomposer -> config that isolates it (all on the same NUN + Hungarian stack)
DECOMPOSITION_CONFIGS = {d: "hungarian_matching" if d == "emd" else f"{d}_decomposition" for d in DECOMPOSERS}

CONFIG_COLORS = dict(zip(CODEC_CONFIGS, [
    "#8d99ae", "#457b9d", "#1d3557", "#00b4d8", "#7209b7", "#ff6d00", "#e63946", "#c9184a", "#3a86ff", "#fb5607",
    "#f4a261", "#2a9d8f", "#e9c46a", "#9b5de5", "#f15bb5", "#06d6a0", "#ffb703",
]))


def main():
    parser = argparse.ArgumentParser(description="Compare CoDec configurations on one dataset.")
    common.add_common_args(parser, n_samples=250)
    parser.add_argument("--configs", default=None, help=f"Comma-separated subset of {list(CODEC_CONFIGS)}")
    args = parser.parse_args()
    configs = args.configs.split(",") if args.configs else list(CODEC_CONFIGS)
    unknown = set(configs) - set(CODEC_CONFIGS)
    if unknown:
        raise ValueError(f"Unknown configs {sorted(unknown)}. Available: {list(CODEC_CONFIGS)}")

    ctx = common.prepare(args, "codec_ablation")
    if ctx.train.X.shape[1] == 1:
        configs = [c for c in configs if c not in MULTIVARIATE_ONLY]
    print(f"{len(ctx.queries)} queries x {len(configs)} configs")

    def method(cfg):
        return lambda sample, target: codec_cf(sample, ctx.model, target_class=target, dataset=ctx.pool, k=args.k,
                                               max_iter=args.max_iter, return_result=True, **CODEC_CONFIGS[cfg])

    results = common.run(ctx, {c: method(c) for c in configs}, key="config")
    summary = common.summarize(results, "config", list(CODEC_CONFIGS), component_sparsity=True)
    common.save(ctx, results, summary, "config", CONFIG_COLORS, f"{args.dataset} - CoDec strategy ablation")


if __name__ == "__main__":
    main()
