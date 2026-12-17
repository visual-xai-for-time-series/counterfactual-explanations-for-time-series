"""Pilot experiment connecting attribution techniques to CoDec's exact additive
decompositions on one dataset (FordA) and one classifier (TCN).

For each query and each of the 8 decomposers, matched query->donor component
deltas ``delta_s`` satisfy ``x_ref_eff - x = sum_s delta_s`` (exact sum).
Path-integrated gradients (20 midpoint steps from ``x`` to ``x_ref_eff``) on
the target margin ``M(z) = f(z)[target] - f(z)[orig]`` therefore decompose
additively across components:

    A_IG(s) = <avg_grad, delta_s>,   sum_s A_IG(s) ~= M(x_ref_eff) - M(x).

We also compute black-box single-component occlusion ``A_occ(s) = M(x + delta_s) - M(x)``
and compare discrete CoDec widening (``k=5``, ``max_iter=25``) across four
component orderings:

- ``cost``      ascending Hungarian matching cost (CoDec default)
- ``occlusion`` descending black-box occlusion ``A_occ(s)``
- ``ig``        descending path-integrated gradients ``A_IG(s)``
- ``ig_eff``    descending proximity-normalized IG ``A_IG(s) / (||delta_s||_2 + 1e-8)``

Outputs go to ``results/attribution_pilot_<dataset>_<tag>/``:
``results.csv``, ``summary.csv``, and ``example_query.npz``.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

import common
from cfts.cf__abstract.abstract import ensure_ncl
from cfts.cf_codec.codec import Slot
from cfts.cf_codec.decompositions import DECOMPOSERS, make_decomposer
from cfts.cf_codec.matching import match
from cfts.metrics import evaluate_counterfactual

ORDERINGS = ("cost", "occlusion", "ig", "ig_eff")
N_IG_STEPS = 20


def component_label(dec_name: str, comp_idx: int, n_comps: int) -> str:
    """Human-readable semantic component label matching ``cfts.cf_codec.decompositions``."""
    if dec_name == "eigen":
        return "residual" if (n_comps > 1 and comp_idx == n_comps - 1) else f"mode_{comp_idx + 1}"
    if dec_name == "quantile":
        names = ("trend", "spikes", "noise")
        return names[comp_idx] if comp_idx < len(names) else f"comp_{comp_idx}"
    if dec_name == "stl":
        if n_comps == 3:
            return ("trend", "seasonal", "residual")[comp_idx]
        return f"fb_band_{comp_idx + 1}"
    if dec_name == "fourier":
        if comp_idx == 0:
            return "band_1_low"
        if n_comps > 1 and comp_idx == n_comps - 1:
            return f"band_{n_comps}_high"
        return f"band_{comp_idx + 1}"
    if dec_name == "wavelet":
        return "approx" if comp_idx == 0 else f"d{n_comps - comp_idx}"
    if dec_name == "emd":
        return "residual" if (n_comps > 1 and comp_idx == n_comps - 1) else f"imf_{comp_idx + 1}"
    if dec_name == "shapelet":
        return "remainder" if (n_comps > 1 and comp_idx == n_comps - 1) else f"window_{comp_idx + 1}"
    if dec_name == "changepoint":
        return f"seg_{comp_idx + 1}"
    return f"comp_{comp_idx}"


def _compose(decomposer, q_comps: list[np.ndarray], slots: list[Slot], active_indices: list[int]) -> np.ndarray:
    comps = [q.copy() for q in q_comps]
    for i in active_indices:
        s = slots[i]
        comps[s.channel][s.comp] = s.donor
    return np.stack([decomposer.reconstruct(c) for c in comps]).astype(np.float32)


def _component_ig(
    model: torch.nn.Module,
    device: torch.device,
    x: np.ndarray,
    x_ref_eff: np.ndarray,
    deltas: list[np.ndarray],
    channels: list[int],
    orig: int,
    target: int,
    n_steps: int = N_IG_STEPS,
) -> tuple[np.ndarray, np.ndarray]:
    """Path-integrated gradients of target margin from ``x`` to ``x_ref_eff``."""
    x_t = torch.as_tensor(x, device=device, dtype=torch.float32)[None]
    diff_t = torch.as_tensor(x_ref_eff - x, device=device, dtype=torch.float32)[None]
    alphas = (torch.arange(n_steps, device=device, dtype=torch.float32) + 0.5) / n_steps
    grad_sum = torch.zeros_like(x_t[0])
    chunk = 4 if x.shape[-1] > 2000 else n_steps
    for i in range(0, n_steps, chunk):
        a = alphas[i : i + chunk]
        z = (x_t + a[:, None, None] * diff_t).requires_grad_(True)
        out = model(z)
        margin = (out[:, target] - out[:, orig]).sum()
        grad_sum = grad_sum + torch.autograd.grad(margin, z)[0].sum(dim=0).detach()
    avg_grad = (grad_sum / n_steps).cpu().numpy()
    a_ig = np.array([float(np.dot(avg_grad[c], d)) for c, d in zip(channels, deltas)], dtype=np.float64)
    raw_ig = avg_grad * (x_ref_eff - x)
    return a_ig, raw_ig


def _order_slots(ordering: str, slots: list[Slot], a_occ: np.ndarray, a_ig: np.ndarray, norms: np.ndarray) -> list[int]:
    if ordering == "cost":
        key = np.array([s.cost for s in slots], dtype=np.float64)
        return list(np.argsort(key, kind="stable"))
    if ordering == "occlusion":
        return list(np.argsort(-a_occ, kind="stable"))
    if ordering == "ig":
        return list(np.argsort(-a_ig, kind="stable"))
    if ordering == "ig_eff":
        eff = a_ig / (norms + 1e-8)
        return list(np.argsort(-eff, kind="stable"))
    raise ValueError(f"Unknown ordering: {ordering}")


def main():
    parser = argparse.ArgumentParser(description="Attribution x Decomposition pilot on one dataset and classifier.")
    common.add_common_args(parser, n_samples=250)
    for act in parser._actions:
        if act.dest == "dataset":
            act.required = False
    parser.set_defaults(dataset="FordA", model="tcn", seed=13, k=5, max_iter=25)
    args = parser.parse_args()

    ctx = common.prepare(args, "attribution_pilot")
    out_dir = args.out_dir or os.path.join(common.RESULTS_DIR, f"attribution_pilot_{args.dataset.lower()}_{ctx.tag}")
    os.makedirs(out_dir, exist_ok=True)

    sample0 = np.asarray(ctx.test[ctx.queries[0]][0], dtype=np.float32)
    sample0_cl, pool_arr, _ = ensure_ncl(sample0, ctx.pool)
    pool_labels = np.array([np.argmax(y) if np.ndim(y) else int(y) for _, y in ctx.pool])
    model_fn = lambda ts: common.predict_batch(ctx.model, np.asarray(ts)[None], ctx.device)[0]  # noqa: E731

    decomposers = {name: make_decomposer(name) for name in DECOMPOSERS}
    records = []
    best_example = None

    for qi, idx in enumerate(ctx.queries):
        if (qi + 1) % 25 == 0 or qi == 0:
            print(f"  [{qi + 1}/{len(ctx.queries)}] query {idx}", flush=True)
        sample, label = ctx.test[idx]
        x, _, _ = ensure_ncl(np.asarray(sample, dtype=np.float32), ctx.pool)
        scores0 = model_fn(x)
        pred, true = int(np.argmax(scores0)), int(np.argmax(label))
        target = int(np.argsort(scores0)[-2])
        m_orig = float(scores0[target] - scores0[pred])

        t_pool = pool_arr[pool_labels == target]
        if len(t_pool) == 0:
            t_pool = pool_arr[pool_labels != pred]
        dist = np.linalg.norm((t_pool - x[None]).reshape(len(t_pool), -1), axis=1)
        donor_order = np.argsort(dist, kind="stable")[: args.k]

        for dec_name, decomposer in decomposers.items():
            q_comps = [decomposer.decompose(x[c]) for c in range(x.shape[0])]

            # Cache donor decomposition + attributions lazily per donor position
            donor_cache: dict[int, dict] = {}

            def get_donor(pos: int) -> dict:
                if pos in donor_cache:
                    return donor_cache[pos]
                d_series = t_pool[donor_order[pos]]
                slots, deltas, channels, slot_labels = [], [], [], []
                for c, q in enumerate(q_comps):
                    ref = decomposer.decompose(d_series[c])
                    r_idx, cost = match(q, ref, "hungarian", "dominant_frequency")
                    n_c = len(q)
                    for i, j in enumerate(r_idx):
                        donor_c = ref[j] if j >= 0 else np.zeros_like(q[i])
                        slots.append(Slot(c, i, donor_c, float(cost[i])))
                        deltas.append((donor_c - q[i]).astype(np.float32))
                        channels.append(c)
                        slot_labels.append(component_label(dec_name, i, n_c))
                norms = np.array([float(np.linalg.norm(d)) for d in deltas], dtype=np.float64)
                x_ref_eff = x.copy()
                for c, d in zip(channels, deltas):
                    x_ref_eff[c] += d
                # Single-component occlusion batch (exact additive update)
                occ_batch = np.repeat(x[None], len(slots), axis=0)
                for i, (c, d) in enumerate(zip(channels, deltas)):
                    occ_batch[i, c] += d
                occ_scores = common.predict_batch(ctx.model, occ_batch, ctx.device)
                a_occ = (occ_scores[:, target] - occ_scores[:, pred]) - m_orig
                # Path IG
                ref_scores = common.predict_batch(ctx.model, x_ref_eff[None], ctx.device)[0]
                m_ref = float(ref_scores[target] - ref_scores[pred])
                a_ig, raw_ig = _component_ig(ctx.model, ctx.device, x, x_ref_eff, deltas, channels, pred, target)
                comp_err = abs(float(a_ig.sum()) - (m_ref - m_orig))
                pos_ig = np.maximum(a_ig, 0.0)
                top1_share = float(pos_ig.max() / pos_ig.sum()) if pos_ig.sum() > 1e-12 else 0.0
                info = dict(
                    slots=slots, deltas=deltas, channels=channels, slot_labels=slot_labels,
                    norms=norms, x_ref_eff=x_ref_eff, a_occ=a_occ, a_ig=a_ig, raw_ig=raw_ig,
                    comp_err=comp_err, top1_share=top1_share,
                )
                donor_cache[pos] = info
                return info

            # Precompute donor 0 stats so all orderings share the same donor-0 IG completeness / concentration log
            d0 = get_donor(0)
            per_ordering_out = {}

            for ordering in ORDERINGS:
                t0 = time.time()
                best = dict(
                    x=x.copy(), scores=scores0, key=float(scores0[target]), n_comps=0, steps=0, valid=False,
                    active_indices=[], slots=d0["slots"], slot_labels=d0["slot_labels"], donor_pos=-1,
                )
                n_queries = 0
                for pos in range(len(donor_order)):
                    if n_queries >= args.max_iter:
                        break
                    dinfo = get_donor(pos)
                    slots, deltas = dinfo["slots"], dinfo["deltas"]
                    order = _order_slots(ordering, slots, dinfo["a_occ"], dinfo["a_ig"], dinfo["norms"])
                    active = []
                    cand = x.copy()
                    for slot_i in order:
                        if n_queries >= args.max_iter:
                            break
                        active.append(slot_i)
                        cand[slots[slot_i].channel] += deltas[slot_i]
                        n_queries += 1
                        s = model_fn(cand)
                        lbl = int(np.argmax(s))
                        valid = lbl == target
                        if valid or float(s[target]) > best["key"]:
                            best = dict(
                                x=cand.copy(), scores=s, key=float(s[target]), n_comps=len(active),
                                steps=n_queries, valid=valid, active_indices=list(active),
                                slots=slots, slot_labels=dinfo["slot_labels"], donor_pos=pos,
                            )
                        if valid:
                            break
                    if best["valid"]:
                        break
                elapsed = time.time() - t0
                m = evaluate_counterfactual(
                    x.reshape(-1, x.shape[-1]), best["x"].reshape(-1, x.shape[-1]),
                    model=model_fn, target_class=target, reference_data=None, dtw_max_length=0,
                )
                changed_idx = best["active_indices"]
                changed_slots = [best["slots"][i] for i in changed_idx]
                changed_labels = [best["slot_labels"][i] for i in changed_idx]
                rec = {
                    "dataset": args.dataset, "seed": args.seed, "sample_idx": idx,
                    "decomposition": dec_name, "ordering": ordering,
                    "true_label": true, "pred_orig": pred, "correct": pred == true, "target_class": target,
                    "validity": m["validity"], "normalized_distance": m["normalized_distance"],
                    "l2_norm": m["l2_distance"], "sparsity_pct": m["sparsity"],
                    "n_components_changed": best["n_comps"], "n_search_steps": best["steps"],
                    "elapsed": elapsed, "ig_completeness_err": d0["comp_err"], "top1_pos_share": d0["top1_share"],
                    "donor_pos": int(best["donor_pos"]),
                    "n_total_components": int(len(best["slots"])),
                    "n_channels_changed": int(len({s.channel for s in changed_slots})),
                    "changed_slots": ";".join(f"ch{s.channel}:{s.comp}" for s in changed_slots),
                    "changed_labels": ";".join(changed_labels),
                    "changed_channels": ";".join(str(c) for c in dict.fromkeys(s.channel for s in changed_slots)),
                    "first_changed_label": changed_labels[0] if changed_labels else "",
                }
                records.append(rec)
                per_ordering_out[ordering] = (best, m, changed_labels)

            # Save an illustrative univariate eigen query where IG flips in 1 component vs >=2 for cost
            if dec_name == "eigen" and pred == true and x.shape[0] == 1:
                b_cost, m_cost, lbls_cost = per_ordering_out["cost"]
                b_ig, m_ig, lbls_ig = per_ordering_out["ig"]
                if b_cost["valid"] and b_ig["valid"] and b_ig["n_comps"] == 1 and b_cost["n_comps"] >= 2:
                    gain = float(m_cost["normalized_distance"] - m_ig["normalized_distance"])
                    if best_example is None or gain > best_example["gain"]:
                        best_example = dict(
                            gain=gain, query_idx=idx, pred_orig=pred, target_class=target,
                            x=x[0], x_ref_eff=d0["x_ref_eff"][0], raw_ig=d0["raw_ig"][0],
                            comps_q=q_comps[0], deltas=np.stack(d0["deltas"]),
                            a_ig=d0["a_ig"], a_occ=d0["a_occ"],
                            match_costs=np.array([s.cost for s in d0["slots"]]),
                            cf_cost=b_cost["x"][0], cf_ig=b_ig["x"][0],
                            nd_cost=float(m_cost["normalized_distance"]), nd_ig=float(m_ig["normalized_distance"]),
                            ncomp_cost=int(b_cost["n_comps"]), ncomp_ig=int(b_ig["n_comps"]),
                            steps_cost=int(b_cost["steps"]), steps_ig=int(b_ig["steps"]),
                            comp_err=float(d0["comp_err"]),
                            changed_labels_cost=np.array(lbls_cost),
                            changed_labels_ig=np.array(lbls_ig),
                        )

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(out_dir, "results.csv"), index=False)

    def summarize_group(group_cols):
        g = df.groupby(group_cols, sort=False)
        out = pd.DataFrame({
            "n_total": g.size(),
            "validity_rate": g["validity"].mean(),
            "n_search_steps_mean": g["n_search_steps"].mean(),
            "ig_completeness_err_mean": g["ig_completeness_err"].mean(),
            "top1_pos_share_mean": g["top1_pos_share"].mean(),
        })
        v = df[df["validity"] == 1.0].groupby(group_cols, sort=False)
        for col in ("normalized_distance", "l2_norm", "n_components_changed", "n_channels_changed", "sparsity_pct"):
            out[f"{col}_mean"] = v[col].mean()
        return out.reset_index()

    summary = summarize_group(["decomposition", "ordering"])
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    overall = summarize_group(["ordering"])
    overall.to_csv(os.path.join(out_dir, "overall.csv"), index=False)

    # Summarize which semantic components were swapped across valid counterfactuals
    cc_rows = []
    valid_df = df[df["validity"] == 1.0]
    for (dec_name, ordering), grp in valid_df.groupby(["decomposition", "ordering"], sort=False):
        n_val = len(grp)
        swap_cnt, slot_cnt, first_cnt = {}, {}, {}
        for _, r in grp.iterrows():
            raw_lbls = str(r["changed_labels"])
            lbls = [lbl for lbl in raw_lbls.split(";") if lbl] if raw_lbls and raw_lbls != "nan" else []
            for lbl in set(lbls):
                swap_cnt[lbl] = swap_cnt.get(lbl, 0) + 1
            for lbl in lbls:
                slot_cnt[lbl] = slot_cnt.get(lbl, 0) + 1
            f_lbl = str(r["first_changed_label"])
            if f_lbl and f_lbl != "nan":
                first_cnt[f_lbl] = first_cnt.get(f_lbl, 0) + 1
        for lbl in sorted(swap_cnt, key=lambda k: (-swap_cnt[k], k)):
            cc_rows.append({
                "dataset": args.dataset,
                "decomposition": dec_name,
                "ordering": ordering,
                "component_label": lbl,
                "n_valid_queries": int(n_val),
                "swap_count": int(swap_cnt[lbl]),
                "swap_rate": float(swap_cnt[lbl] / n_val),
                "slot_swap_count": int(slot_cnt.get(lbl, 0)),
                "first_pick_count": int(first_cnt.get(lbl, 0)),
                "first_pick_rate": float(first_cnt.get(lbl, 0) / n_val),
            })
    comp_df = pd.DataFrame(cc_rows, columns=[
        "dataset", "decomposition", "ordering", "component_label",
        "n_valid_queries", "swap_count", "swap_rate", "slot_swap_count", "first_pick_count", "first_pick_rate",
    ])
    comp_df.to_csv(os.path.join(out_dir, "component_changes.csv"), index=False)

    if best_example is not None:
        np.savez(os.path.join(out_dir, "example_query.npz"), **{k: v for k, v in best_example.items() if k != "gain"})
        print(f"\nSaved example_query.npz (query {best_example['query_idx']}: "
              f"cost {best_example['ncomp_cost']} comps / nd={best_example['nd_cost']:.4f} vs. "
              f"ig {best_example['ncomp_ig']} comp / nd={best_example['nd_ig']:.4f})")

    print(f"\n=== Overall across 8 decomposers ({args.dataset} + {ctx.tag}, seed {args.seed}, {len(ctx.queries)} queries) ===")
    print(overall.to_string(index=False))
    print("\n=== By decomposition x ordering ===")
    print(summary.to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
