"""
cf_codec.codec - CoDec: modular decomposition-based counterfactual search.

Generalizes IMFACT (EMD, one nearest-unlike-neighbour donor, index-matched
IMF swaps - ``cfts/cf_imfact``) into an encode -> intervene -> decode search
with swappable parts:

1. reference selection - ``"nun"`` (k nearest donors, tried in order),
   ``"hybrid"`` (ranked by distance and classifier margin) or ``"composite"``
   (one donor per component, stitched from the k nearest donors);
2. decomposition - see :mod:`cfts.cf_codec.decompositions`;
3. matching - see :mod:`cfts.cf_codec.matching`;
4. search - which components to blend toward their donor, and how far
   (``search_strategy``, see :class:`CoDecPipeline`).

The pipeline returns the first candidate the classifier assigns to the
target class, or the candidate with the highest target score if the
``max_iter`` budget runs out.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterator, NamedTuple, Tuple

import numpy as np
import torch

from cfts.cf__abstract.abstract import (
    detach_to_numpy,
    ensure_ncl,
    numpy_to_torch,
    revert_orientation,
    subsample_dataset,
)
from cfts.cf_codec.decompositions import Decomposer, make_decomposer
from cfts.cf_codec.matching import match

SEARCH_STRATEGIES = ("discrete", "graduated", "coarse_to_fine", "single_feature")
REFERENCE_SELECTIONS = ("nun", "hybrid", "composite")


@dataclass
class CoDecResult:
    x_cf: np.ndarray
    scores: np.ndarray
    valid: bool
    n_substitutions: int  # number of components touched, not time points
    substituted_components: list  # [(channel, component_idx), ...]
    proximity: float  # L2 distance to the query
    reference_index: int  # position in the donor ranking; -1 for composite / none
    history: list = field(default_factory=list)  # one entry per classifier query


class Slot(NamedTuple):
    """One substitutable component: query component ``comp`` of ``channel``,
    its matched ``donor`` component and the matching ``cost``."""

    channel: int
    comp: int
    donor: np.ndarray
    cost: float


def _minmax(v: np.ndarray) -> np.ndarray:
    span = v.max() - v.min()
    return (v - v.min()) / span if span > 1e-12 else np.zeros_like(v)


class CoDecPipeline:
    """Framework-agnostic CoDec search.

    ``predict_fn`` maps a batch ``(N, C, L)`` to scores ``(N, n_classes)``.

    Search strategies (each step is one classifier query):

    - ``"discrete"``: add components cheapest-first, blending each to ``blend``
      (1.0 = full swap) - IMFACT's greedy widening.
    - ``"graduated"``: advance the blend weight of every unlocked component by
      ``graduated_step`` (scaled by its remaining distance to the donor); unlock
      the next component once all are fully swapped.
    - ``"coarse_to_fine"``: try each new component at ``escalation_levels``
      before committing it as a full swap.
    - ``"single_feature"``: discrete widening restricted to one channel at a
      time, channels ordered by ``channel_score`` (``"variance"`` - most
      varying component, or ``"distance"`` - largest matching cost).

    For ``"nun"``/``"hybrid"`` the schedule is replayed for each of the ``k``
    ranked donors until a valid counterfactual is found or the budget is spent.
    """

    def __init__(
        self,
        decomposer: Decomposer,
        predict_fn: Callable[[np.ndarray], np.ndarray],
        reference_selection: str = "composite",
        matching: str = "hungarian",
        cost_fn: str = "dominant_frequency",
        search_strategy: str = "discrete",
        blend: float = 1.0,
        k: int = 5,
        max_iter: int = 20,
        graduated_step: float = 0.2,
        escalation_levels: tuple = (0.25, 0.5, 0.75, 1.0),
        channel_score: str = "variance",
    ):
        if reference_selection not in REFERENCE_SELECTIONS:
            raise ValueError(f"reference_selection must be one of {REFERENCE_SELECTIONS}")
        if search_strategy not in SEARCH_STRATEGIES:
            raise ValueError(f"search_strategy must be one of {SEARCH_STRATEGIES}")
        if channel_score not in ("variance", "distance"):
            raise ValueError("channel_score must be 'variance' or 'distance'")
        self.decomposer = decomposer
        self.predict_fn = predict_fn
        self.reference_selection = reference_selection
        self.matching = matching
        self.cost_fn = cost_fn
        self.search_strategy = search_strategy
        self.blend = blend
        self.k = k
        self.max_iter = max_iter
        self.graduated_step = graduated_step
        self.escalation_levels = tuple(escalation_levels)
        self.channel_score = channel_score

    # -- reference selection ------------------------------------------------

    def _rank_donors(self, x, pool, label_orig, target_class) -> np.ndarray:
        dist = np.linalg.norm((pool - x[None]).reshape(len(pool), -1), axis=1)
        if self.reference_selection == "hybrid" and target_class is not None:
            scores = self.predict_fn(pool)
            margin = scores[:, target_class] - scores[:, label_orig]
            dist = 0.6 * _minmax(dist) + 0.4 * (1.0 - _minmax(margin))
        return np.argsort(dist, kind="stable")[: self.k]

    def _slots(self, query: list, donor: np.ndarray) -> list[Slot]:
        slots = []
        for c, q in enumerate(query):
            ref = self.decomposer.decompose(donor[c])
            idx, cost = match(q, ref, self.matching, self.cost_fn)
            slots += [Slot(c, i, ref[j] if j >= 0 else np.zeros_like(q[i]), float(cost[i])) for i, j in enumerate(idx)]
        return slots

    def _composite_slots(self, query: list, donors: np.ndarray) -> list[Slot]:
        """Per query component, the cheapest matched component over all donors."""
        slots = []
        for c, q in enumerate(query):
            best_donor, best_cost = q.copy(), np.full(len(q), np.inf)
            for d in donors:
                ref = self.decomposer.decompose(d[c])
                idx, cost = match(q, ref, self.matching, self.cost_fn)
                better = (idx >= 0) & (cost < best_cost)
                best_donor[better], best_cost[better] = ref[idx[better]], cost[better]
            slots += [Slot(c, i, best_donor[i], float(best_cost[i])) for i in range(len(q))]
        return slots

    def _references(self, x, pool, label_orig, target_class) -> Iterator[tuple[int, list[Slot]]]:
        query = self._query
        order = self._rank_donors(x, pool, label_orig, target_class)
        if self.reference_selection == "composite":
            yield -1, self._composite_slots(query, pool[order])
        else:
            for pos, i in enumerate(order):
                yield pos, self._slots(query, pool[i])

    # -- search schedules: each yields {slot index: blend weight} --------------

    def _discrete(self, slots, order) -> Iterator[dict]:
        active = []
        for i in order:
            active.append(i)
            yield {j: self.blend for j in active}

    def _coarse_to_fine(self, slots, order) -> Iterator[dict]:
        committed = {}
        for i in order:
            for level in self.escalation_levels:
                yield {**committed, i: level}
            committed[i] = 1.0

    def _graduated(self, slots, order) -> Iterator[dict]:
        dist = [np.linalg.norm(s.donor - self._query[s.channel][s.comp]) for s in slots]
        order, t = list(order), {}
        while True:
            if not t or all(w >= 1.0 for w in t.values()):
                if not order:
                    return
                t[order.pop(0)] = 0.0
            remaining = {i: (1.0 - w) * dist[i] for i, w in t.items()}
            top = max(remaining.values())
            for i in t:
                t[i] = min(1.0, t[i] + self.graduated_step * (remaining[i] / top if top > 1e-12 else 1.0))
            yield dict(t)

    def _single_feature(self, slots, order) -> Iterator[dict]:
        channels = sorted({s.channel for s in slots})
        if self.channel_score == "variance":
            score = {c: max(np.var(comp) for comp in self._query[c]) for c in channels}
        else:
            score = {c: max(s.cost for s in slots if s.channel == c) for c in channels}
        for c in sorted(channels, key=lambda c: -score[c]):
            yield from self._discrete(slots, [i for i in order if slots[i].channel == c])

    # -- main loop ------------------------------------------------------------

    def _compose(self, slots: list[Slot], weights: dict) -> np.ndarray:
        comps = [q.copy() for q in self._query]
        for i, t in weights.items():
            s = slots[i]
            comps[s.channel][s.comp] = (1.0 - t) * self._query[s.channel][s.comp] + t * s.donor
        return np.stack([self.decomposer.reconstruct(c) for c in comps]).astype(np.float32)

    def run(self, x: np.ndarray, pool: np.ndarray, label_orig: int, target_class: int | None,
            verbose: bool = False) -> CoDecResult:
        """``x``: query ``(C, L)``; ``pool``: non-empty donor series ``(N, C, L)``
        from the target class (or any class but ``label_orig``)."""
        def is_valid(label):
            return label == target_class if target_class is not None else label != label_orig

        def rank_key(scores):
            return scores[target_class] if target_class is not None else -scores[label_orig]

        self._query = [self.decomposer.decompose(x[c]) for c in range(x.shape[0])]
        schedule = getattr(self, f"_{self.search_strategy}")
        scores0 = self.predict_fn(x[None])[0]
        best = dict(x=x.copy(), scores=scores0, key=rank_key(scores0), comps=[], ref=-1, valid=False)
        history = []

        for ref_pos, slots in self._references(x, pool, label_orig, target_class):
            order = list(np.argsort([s.cost for s in slots], kind="stable"))
            for weights in schedule(slots, order):
                if len(history) >= self.max_iter:
                    break
                cand = self._compose(slots, weights)
                scores = self.predict_fn(cand[None])[0]
                label = int(np.argmax(scores))
                comps = [(slots[i].channel, slots[i].comp) for i in weights]
                valid = is_valid(label)
                history.append(dict(reference=ref_pos, components=comps,
                                    weights=[round(float(w), 3) for w in weights.values()],
                                    predicted=label, valid=valid))
                if verbose:
                    print(f"[CoDec] iter {len(history):3d} ref={ref_pos} n={len(comps)} predicted={label} valid={valid}")
                if valid or rank_key(scores) > best["key"]:
                    best = dict(x=cand, scores=scores, key=rank_key(scores), comps=comps, ref=ref_pos, valid=valid)
                if valid:
                    break
            if best["valid"] or len(history) >= self.max_iter:
                break

        return CoDecResult(
            x_cf=best["x"], scores=best["scores"], valid=best["valid"], n_substitutions=len(best["comps"]),
            substituted_components=best["comps"], proximity=float(np.linalg.norm(best["x"] - x)),
            reference_index=best["ref"], history=history,
        )


####
# CoDec: Counterfactual Decomposition (2026, in progress)
#
# Paper: N/A yet - generalizes IMFACT (Schlegel et al., XKDD @ ECML-PKDD 2026,
#        see cfts/cf_imfact/imfact.py) into a modular framework.
#
# Strategy: encode -> intervene -> decode. Decompose the query and target-class
# donors into components, align them, and blend the cheapest-to-swap
# components toward their donors until the classifier flips.
####

def codec_cf(
    sample: np.ndarray | list,
    model: torch.nn.Module,
    target_class: int | None = None,
    dataset: list | np.ndarray = None,
    decomposition: str = "emd",
    reference_selection: str = "composite",
    matching: str = "hungarian",
    cost_fn: str = "dominant_frequency",
    perturbation: str = "replace",
    interpolate_step: float = 0.5,
    search_strategy: str = "discrete",
    graduated_step: float = 0.2,
    escalation_levels: tuple = (0.25, 0.5, 0.75, 1.0),
    channel_score: str = "variance",
    k: int = 5,
    max_iter: int = 20,
    max_imfs: int = 6,
    decomposer_kwargs: dict | None = None,
    max_samples: int | None = None,
    verbose: bool = False,
    return_result: bool = False,
    *args,
    **kwargs,
) -> Tuple[np.ndarray, np.ndarray]:
    """CoDec counterfactual for time series classification.

    Parameters
    ----------
    sample: query series, ``(L,)``, ``(C, L)`` or ``(L, C)``.
    model: PyTorch classifier, ``forward(B, C, L) -> (B, n_classes)``.
    target_class: desired class; ``None`` accepts any other class.
    dataset: donor pool, a sequence of ``(x, y)`` pairs (``y`` index or one-hot).
    decomposition: a key of :data:`cfts.cf_codec.decompositions.DECOMPOSERS`.
    reference_selection: ``"composite"``, ``"nun"`` or ``"hybrid"``.
    matching / cost_fn: see :func:`cfts.cf_codec.matching.match`.
    perturbation: ``"replace"`` (full swap) or ``"interpolate"`` (blend
        ``interpolate_step`` toward the donor); used by ``"discrete"`` and
        ``"single_feature"`` search.
    search_strategy, graduated_step, escalation_levels, channel_score:
        see :class:`CoDecPipeline`.
    k: number of ranked donors.
    max_iter: classifier-query budget.
    max_imfs: IMF cap for ``decomposition="emd"``.
    decomposer_kwargs: extra constructor arguments for the decomposer.
    max_samples: optional stratified cap on ``dataset``.
    return_result: also return the :class:`CoDecResult`.

    Returns
    -------
    ``(counterfactual, scores)`` (plus the result if ``return_result``), the
    counterfactual in the orientation of ``sample``.
    """
    device = next(model.parameters()).device
    if max_samples is not None:
        dataset = subsample_dataset(dataset, max_samples)
    sample_cl, pool, ori = ensure_ncl(sample, dataset)
    labels = np.array([np.argmax(y) if np.ndim(y) else int(y) for _, y in dataset])

    def predict(batch: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([
                detach_to_numpy(model(numpy_to_torch(batch[i : i + 256], device)))
                for i in range(0, len(batch), 256)
            ])

    scores_orig = predict(sample_cl[None])[0]
    label_orig = int(np.argmax(scores_orig))
    pool = pool[labels == target_class] if target_class is not None else pool[labels != label_orig]

    if len(pool) == 0:  # no donors: return the query unchanged
        x_cf = revert_orientation(sample_cl, ori)
        result = CoDecResult(x_cf, scores_orig, False, 0, [], 0.0, -1)
        return (x_cf, scores_orig, result) if return_result else (x_cf, scores_orig)

    dec_kwargs = {"max_imfs": max_imfs} if decomposition == "emd" else {}
    dec_kwargs.update(decomposer_kwargs or {})
    pipeline = CoDecPipeline(
        decomposer=make_decomposer(decomposition, **dec_kwargs),
        predict_fn=predict,
        reference_selection=reference_selection,
        matching=matching,
        cost_fn=cost_fn,
        search_strategy=search_strategy,
        blend=interpolate_step if perturbation == "interpolate" else 1.0,
        k=k,
        max_iter=max_iter,
        graduated_step=graduated_step,
        escalation_levels=escalation_levels,
        channel_score=channel_score,
    )
    result = pipeline.run(sample_cl, pool, label_orig, target_class, verbose=verbose)
    result.x_cf = revert_orientation(result.x_cf, ori)
    return (result.x_cf, result.scores, result) if return_result else (result.x_cf, result.scores)
