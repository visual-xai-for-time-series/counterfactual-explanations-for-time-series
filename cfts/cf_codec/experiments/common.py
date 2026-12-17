"""Shared infrastructure for the CoDec experiment scripts: datasets, the fixed
query subset and donor pool, classifiers, metrics, summaries and plots.

Evaluation protocol (identical for every method, config and classifier):

- **Runs**: each run has a seed (``--seed``, default 13) that fixes its query
  subset and its donor pool; results go to ``results/<dataset>_<kind>/seed<seed>/``
  and ``analyze.py`` reports mean ± standard deviation over the runs.
- **Queries**: a class-balanced subset of the *test* split per run, stored in
  ``experiments/subsets/<dataset>_seed<seed>.json``. The file is written once and
  then reused, so every script, method and classifier of a run explains exactly
  the same series. Indices are interleaved by class, so every prefix is itself
  class-balanced and nested in the longer ones. Queries are not filtered by
  classifier correctness (that would tie the subset to one classifier); the
  ``correct`` column records it instead.
- **Target class**: the classifier's second most likely class for the query.
- **Donor / search pool**: a class-balanced subsample of the *train* split
  (``--max-search-samples``), drawn with the run seed, the same list for CoDec
  and every baseline.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
SUBSET_DIR = os.path.join(SCRIPT_DIR, "subsets")
for _p in (REPO_ROOT, os.path.join(REPO_ROOT, "examples")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from base.data import TimeSeriesDataset, collate_sparse  # noqa: E402
from base.model import (  # noqa: E402
    LITEMV, DisjointCNN, InceptionTime, MiniRocket, ResNet, SimpleCNN, SimpleCNNMulti, TCN,
)
from cfts.metrics import evaluate_counterfactual  # noqa: E402

plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update({"font.size": 15})

DATASETS = ["CBF", "ECG5000", "FordA", "Yoga", "TwoPatterns", "FaultDetectionA", "FruitFlies", "Cricket", "Heartbeat"]
SUBSET_SIZE = 500  # length of the stored query ordering; scripts use a prefix of it


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------

def _load_ucr(name: str, split: str):
    from aeon.datasets import load_classification

    root = os.path.join(REPO_ROOT, "data", "UCR")
    try:
        return load_classification(name=name, split=split, extract_path=root)
    except NotImplementedError:  # some archives need a manual unzip
        folder = os.path.join(root, name)
        os.makedirs(folder, exist_ok=True)
        archive = os.path.join(root, f"{name}.zip")
        if not os.path.exists(archive):
            urllib.request.urlretrieve(f"https://timeseriesclassification.com/aeon-toolkit/{name}.zip", archive)
        subprocess.run(["unzip", "-j", "-o", archive, f"{name}_TRAIN.ts", f"{name}_TEST.ts", "-d", folder], check=True)
        return load_classification(name=name, split=split, extract_path=root)


def load_split(name: str, split: str) -> TimeSeriesDataset:
    # Parsing a large .ts file (FruitFlies: 1 GB per split) is slow; cache it as .npz.
    cache = os.path.join(REPO_ROOT, "data", "UCR", name, f"{name}_{split.upper()}.npz")
    if os.path.exists(cache):
        data = np.load(cache)
        X, y = data["X"], data["y"]
    else:
        X, y = _load_ucr(name, split)
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, X=np.asarray(X, dtype=np.float32), y=np.asarray(y).astype(str))
    classes = np.unique(y)  # same sorted order for train and test
    y_onehot = (np.asarray(y)[:, None] == classes[None, :]).astype(np.float32)
    return TimeSeriesDataset(X=np.asarray(X, dtype=np.float32), y=y_onehot, name=name, mapping=[classes])


def labels_of(dataset) -> np.ndarray:
    return np.asarray(dataset.y).argmax(axis=1)


def _balanced_order(labels: np.ndarray, seed: int) -> list[int]:
    """All indices, shuffled within each class and interleaved round-robin
    across classes, so every prefix is as class-balanced as possible."""
    rng = np.random.RandomState(seed)
    buckets = [list(rng.permutation(np.flatnonzero(labels == c))) for c in np.unique(labels)]
    order = []
    while any(buckets):
        order += [int(b.pop(0)) for b in buckets if b]
    return order


def query_subset(name: str, test, n: int, seed: int = 13) -> list[int]:
    """The first ``n`` indices of the run's stored query ordering."""
    path = os.path.join(SUBSET_DIR, f"{name.lower()}_seed{seed}.json")
    if not os.path.exists(path):
        os.makedirs(SUBSET_DIR, exist_ok=True)
        order = _balanced_order(labels_of(test), seed)[:SUBSET_SIZE]
        with open(path, "w") as f:
            json.dump({"dataset": name, "split": "test", "seed": seed, "n_test": len(test), "indices": order}, f)
    with open(path) as f:
        stored = json.load(f)
    if stored["n_test"] != len(test):
        raise ValueError(f"{path} was made for a test split of {stored['n_test']} series, not {len(test)}")
    if n > len(stored["indices"]):
        print(f"Only {len(stored['indices'])} queries available for {name}; using all of them")
    return stored["indices"][:n]


def donor_pool(train, max_n: int, seed: int = 13) -> list:
    """Class-balanced, seeded subsample of the train split as ``(x, y)`` pairs."""
    idx = sorted(_balanced_order(labels_of(train), seed)[:max_n])
    return [train[i] for i in idx]


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

MODEL_ARCHS = ("simplecnn", "resnet", "inception", "minirocket", "disjointcnn", "litemv", "tcn")
DEFAULT_TRAIN_BATCH_SIZE = 256


class EnsembleModel(torch.nn.Module):
    """Averages the softmax outputs of independently trained members."""

    def __init__(self, members: list):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, x):
        return torch.stack([torch.softmax(m(x), dim=-1) for m in self.members]).mean(dim=0)


class StandardizedModel(torch.nn.Module):
    """Per-channel z-scoring with train statistics as the model's first layer,
    so CFs and metrics stay in the raw data space."""

    def __init__(self, net: torch.nn.Module, n_channels: int):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.zeros(1, n_channels, 1))
        self.register_buffer("std", torch.ones(1, n_channels, 1))

    def fit_stats(self, X):
        X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        self.mean.copy_(X.mean(dim=(0, 2)).view_as(self.mean))
        self.std.copy_(X.std(dim=(0, 2)).clamp_min(1e-8).view_as(self.std))

    def forward(self, x):
        return self.net((x - self.mean) / self.std)


def _unwrap(model):
    return model.net if isinstance(model, StandardizedModel) else model


def build_model(n_channels, n_classes, length, arch="simplecnn", n_ensemble=1, standardize=False):
    def one():
        if arch == "simplecnn":
            net = (SimpleCNN(output_channels=n_classes, input_length=length) if n_channels == 1 else
                   SimpleCNNMulti(input_channels=n_channels, output_channels=n_classes, sequence_length=length))
        elif arch == "minirocket":
            net = MiniRocket(input_channels=n_channels, output_channels=n_classes, series_length=length)
        elif arch == "tcn":
            net = TCN(input_channels=n_channels, output_channels=n_classes, input_length=length)
        elif arch == "disjointcnn":
            # Training memory grows with length: micro-batches of 7 at L=5120 take 5.6 GiB.
            net = DisjointCNN(input_channels=n_channels, output_channels=n_classes, chunk_size=min(16, 36000 // length))
        else:
            cls = {"resnet": ResNet, "inception": InceptionTime, "litemv": LITEMV}[arch]
            net = cls(input_channels=n_channels, output_channels=n_classes)
        return StandardizedModel(net, n_channels) if standardize else net

    return one() if n_ensemble <= 1 else EnsembleModel([one() for _ in range(n_ensemble)])


def model_tag(arch, standardize=False, batch_size=DEFAULT_TRAIN_BATCH_SIZE) -> str:
    return (arch + ("_std" if standardize else "") + (f"_bs{batch_size}" if batch_size != DEFAULT_TRAIN_BATCH_SIZE else ""))


def checkpoint_path(ds, n_classes, length, n_channels, tag, n_ensemble=1) -> str:
    suffix = f"_ens{n_ensemble}" if n_ensemble > 1 else ""
    if tag == "simplecnn" and n_channels == 1:
        name = f"simple_cnn_{ds}_{n_classes}_len{length}{suffix}"
    elif tag == "simplecnn":
        name = f"simple_cnn_multi_{ds}_{n_classes}_len{length}_ch{n_channels}{suffix}"
    else:
        name = f"{tag}_{ds}_{n_classes}_len{length}_ch{n_channels}{suffix}"
    return os.path.join(REPO_ROOT, "models", name + ".pth")


def _batches(dataset, batch_size, shuffle):
    for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_sparse):
        yield (x.reshape(x.shape[0], 1, -1) if x.ndim == 2 else x).float(), y.argmax(dim=-1)


def predict_batch(model, X: np.ndarray, device, batch_size: int = 256) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    X = X.reshape(len(X), 1, -1) if X.ndim == 2 else X
    with torch.no_grad():
        return np.concatenate([model(torch.as_tensor(X[i : i + batch_size], device=device)).cpu().numpy()
                               for i in range(0, len(X), batch_size)])


def _macro_f1(model, dataset, device) -> float:
    model.eval()
    return float(f1_score(labels_of(dataset), predict_batch(model, dataset.X, device).argmax(1), average="macro"))


# Training losses (--loss). "full" class weights are N / (K n_c), "sqrt" their square root.
# Smoothing mixes the one-hot target with a uniform distribution, and the example's class weight
# scales its whole smoothed loss. torch's CrossEntropyLoss(weight=..., label_smoothing=...) instead
# weights every smoothing term by the weight of *its* class, which pulls every example toward the
# rarest class (ECG5000, 2 train examples of class 4, collapsed to predicting it). "logit_adjust"
# adds the log class prior to the outputs during training only (Menon et al. 2021).
LOSS_CONFIGS = {
    "plain": dict(weights=None, smoothing=0.0),
    "smooth": dict(weights=None, smoothing=0.1),
    "sqrt": dict(weights="sqrt", smoothing=0.0),
    "sqrt_smooth": dict(weights="sqrt", smoothing=0.1),
    "full": dict(weights="full", smoothing=0.0),
    "full_smooth": dict(weights="full", smoothing=0.1),
    "logit_adjust": dict(weights=None, smoothing=0.0, logit_adjust=True),
}
DEFAULT_LOSS = "sqrt"
LOSS_CONFIG_FILE = os.path.join(SCRIPT_DIR, "loss_configs.json")  # written by loss_sweep.py


def loss_for(tag: str, dataset: str) -> str:
    """The loss chosen by loss_sweep.py for this classifier and dataset, else DEFAULT_LOSS."""
    if os.path.exists(LOSS_CONFIG_FILE):
        with open(LOSS_CONFIG_FILE) as f:
            return json.load(f).get(tag, {}).get(dataset.lower(), DEFAULT_LOSS)
    return DEFAULT_LOSS


class TrainLoss:
    def __init__(self, counts, name: str, device):
        cfg = LOSS_CONFIGS[name]
        counts = np.maximum(np.asarray(counts, dtype=np.float64), 1)
        w = counts.sum() / (len(counts) * counts)
        w = {None: np.ones_like(w), "sqrt": np.sqrt(w), "full": w}[cfg["weights"]]
        self.weight = torch.tensor(w, dtype=torch.float32, device=device)
        self.smoothing = cfg["smoothing"]
        self.log_prior = (torch.tensor(np.log(counts / counts.sum()), dtype=torch.float32, device=device)
                          if cfg.get("logit_adjust") else None)

    def __call__(self, out, t, total=None):
        """Class-weighted mean over the batch. With ``total`` (the summed weight of the full
        batch), a micro-batch returns its share of the full-batch loss."""
        if self.log_prior is not None:
            out = out + self.log_prior
        logp = torch.log_softmax(out, dim=-1)
        loss = (1 - self.smoothing) * -logp.gather(1, t[:, None])[:, 0] - self.smoothing * logp.mean(dim=-1)
        w = self.weight[t]
        return (w * loss).sum() / (w.sum() if total is None else total)


def _train_member(model, train, test, device, epochs, batch_size, loss=DEFAULT_LOSS) -> float:
    """Train one classifier, keeping the epoch with the best test macro F1.
    MiniRocket is fitted in closed form. DisjointCNN accumulates gradients over
    micro-batches (weighted so the sum equals the full-batch loss)."""
    if isinstance(model, StandardizedModel):
        model.fit_stats(train.X)
    net = _unwrap(model)
    if isinstance(net, MiniRocket):
        X = torch.as_tensor(np.asarray(train.X, dtype=np.float32))
        if isinstance(model, StandardizedModel):
            X = ((X.to(model.mean.device) - model.mean) / model.std).cpu()
        net.fit(X.numpy(), labels_of(train))
        return _macro_f1(model, test, device)

    criterion = TrainLoss(np.asarray(train.y).sum(axis=0), loss, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_f1, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        for x, t in _batches(train, batch_size, shuffle=True):
            x, t = x.to(device), t.to(device)
            optimizer.zero_grad()
            if isinstance(net, DisjointCNN):
                total = criterion.weight[t].sum()
                for xc, tc in zip(x.split(net.chunk_size), t.split(net.chunk_size)):
                    criterion(model(xc), tc, total).backward()
            else:
                criterion(model(x), t).backward()
            optimizer.step()
        f1 = _macro_f1(model, test, device)
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f"      epoch {epoch:03d}  test macro F1={f1:.4f}")
    model.load_state_dict(best_state)
    return best_f1


def load_or_train(path, model, train, test, device, epochs, batch_size, loss=DEFAULT_LOSS):
    if os.path.exists(path):
        print(f"Loading model: {path}")
        model.load_state_dict(torch.load(path, map_location=device))
        return model
    members = model.members if isinstance(model, EnsembleModel) else [model]
    for i, member in enumerate(members):
        print(f"  training member {i + 1}/{len(members)} ({epochs} epochs, loss {loss}) ...")
        f1 = _train_member(member, train, test, device, epochs, batch_size, loss)
        print(f"  best macro F1: {f1:.4f}")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved: {path}")
    if len(members) == 1:  # the kept state is the one that scored f1
        _write_f1_cache(path, f1, len(test))
    return model


def _f1_cache_path(path) -> str:
    return os.path.splitext(path)[0] + "_f1.json"


def _write_f1_cache(path, f1, n_test) -> None:
    tmp = _f1_cache_path(path) + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump({"macro_f1": f1, "n_test": n_test}, f)
    os.replace(tmp, _f1_cache_path(path))


def checkpoint_f1(path, model, test, device) -> float:
    """Test macro F1 of a checkpoint, cached next to it as ``<checkpoint>_f1.json``."""
    cache = _f1_cache_path(path)
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        with open(cache) as f:
            stored = json.load(f)
        if stored["n_test"] == len(test):
            return stored["macro_f1"]
    f1 = _macro_f1(model, test, device)
    _write_f1_cache(path, f1, len(test))
    return f1


# ---------------------------------------------------------------------------
# Run context
# ---------------------------------------------------------------------------

@dataclass
class Context:
    dataset: str
    seed: int
    train: TimeSeriesDataset
    test: TimeSeriesDataset
    model: torch.nn.Module
    device: torch.device
    queries: list
    pool: list
    reference_data: np.ndarray
    tag: str
    macro_f1: float
    out_dir: str


def add_common_args(parser: argparse.ArgumentParser, n_samples: int) -> None:
    parser.add_argument("--dataset", required=True, help=f"UCR/UEA dataset name (suite: {DATASETS})")
    parser.add_argument("--n-samples", type=int, default=n_samples,
                        help=f"Number of queries: a prefix of experiments/subsets/<dataset>_seed<seed>.json "
                             f"(default: {n_samples})")
    parser.add_argument("--seed", type=int, default=13, help="Run seed: picks the query subset and the donor pool")
    parser.add_argument("--max-search-samples", type=int, default=500,
                        help="Size of the class-balanced train donor pool shared by all methods (default: 500)")
    parser.add_argument("--k", type=int, default=5, help="CoDec donor pool size (default: 5)")
    parser.add_argument("--max-iter", type=int, default=25, help="CoDec classifier-query budget (default: 25)")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--model", default="simplecnn", choices=MODEL_ARCHS)
    parser.add_argument("--model-file", default=None, help="Checkpoint path (default: models/<model>_<dataset>_...pth)")
    parser.add_argument("--train-epochs", type=int, default=30, help="Epochs if no checkpoint exists (default: 30)")
    parser.add_argument("--loss", default=None, choices=sorted(LOSS_CONFIGS),
                        help="Training loss if no checkpoint exists (default: the choice in loss_configs.json, "
                             f"else {DEFAULT_LOSS})")
    parser.add_argument("--train-batch-size", type=int, default=DEFAULT_TRAIN_BATCH_SIZE,
                        help="Training batch size; a non-default value adds '_bs<N>' to checkpoint/results names")
    parser.add_argument("--standardize", action="store_true",
                        help="Z-score channels inside the model; adds '_std' to checkpoint/results names")
    parser.add_argument("--n-ensemble", type=int, default=1, help="Average this many independently trained models")


def results_dir(dataset: str, kind: str, tag: str, seed: int | None = None) -> str:
    """``results/<dataset>_<kind>[_<tag>]``, or one run's ``seed<seed>`` subfolder of it."""
    name = f"{dataset.lower()}_{kind}"
    folder = os.path.join(RESULTS_DIR, name if tag == "simplecnn" else f"{name}_{tag}")
    return folder if seed is None else os.path.join(folder, f"seed{seed}")


def prepare(args, kind: str) -> Context:
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, test = load_split(args.dataset, "train"), load_split(args.dataset, "test")
    n_classes, (n_channels, length) = train.y.shape[1], train.X.shape[1:]
    print(f"{args.dataset}: {n_classes} classes, {n_channels} channel(s), length {length}, "
          f"train {len(train)}, test {len(test)} | device {device}")

    tag = model_tag(args.model, args.standardize, args.train_batch_size)
    path = args.model_file or checkpoint_path(args.dataset.lower(), n_classes, length, n_channels, tag, args.n_ensemble)
    model = build_model(n_channels, n_classes, length, args.model, args.n_ensemble, args.standardize).to(device)
    loss = args.loss or loss_for(tag, args.dataset)
    model = load_or_train(path, model, train, test, device, args.train_epochs, args.train_batch_size, loss).eval()
    macro_f1 = checkpoint_f1(path, model, test, device)
    print(f"Classifier {tag}: test macro F1 {macro_f1:.4f}")

    out_dir = args.out_dir or results_dir(args.dataset, kind, tag, args.seed)
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.RandomState(0)
    reference_data = np.asarray(train.X, dtype=np.float32)[np.sort(rng.permutation(len(train))[:256])]
    return Context(args.dataset, args.seed, train, test, model, device,
                   query_subset(args.dataset, test, args.n_samples, args.seed),
                   donor_pool(train, args.max_search_samples, args.seed), reference_data, tag, macro_f1, out_dir)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def run(ctx: Context, methods: dict, key: str) -> pd.DataFrame:
    """Run every method on every query. ``methods[name](sample, target_class)``
    returns ``(cf, scores)`` or ``(cf, scores, CoDecResult)``."""
    model_fn = lambda ts: predict_batch(ctx.model, np.asarray(ts)[None], ctx.device)[0]  # noqa: E731
    records = []
    for i, idx in enumerate(ctx.queries):
        print(f"  [{i + 1}/{len(ctx.queries)}] query {idx}", flush=True)
        sample, label = ctx.test[idx]
        sample = np.asarray(sample, dtype=np.float32)
        scores = model_fn(sample)
        pred, true = int(np.argmax(scores)), int(np.argmax(label))
        target = int(np.argsort(scores)[-2])
        for name, method in methods.items():
            rec = {"sample_idx": idx, key: name, "true_label": true, "pred_orig": pred, "correct": pred == true,
                   "target_class": target, "validity": 0.0, "error": None}
            start = time.time()
            try:
                out = method(sample, target)
            except Exception as exc:
                records.append({**rec, "elapsed": time.time() - start, "error": f"{type(exc).__name__}: {exc}"})
                continue
            rec["elapsed"] = time.time() - start
            cf, cf_scores = out[0], out[1]
            if cf is None or cf_scores is None:
                records.append({**rec, "error": "Method returned None"})
                continue
            if len(out) > 2:
                rec.update(n_components_changed=out[2].n_substitutions, n_iter=len(out[2].history))
            cf = np.asarray(cf, dtype=np.float32).reshape(sample.shape)
            s = np.asarray(cf_scores, dtype=np.float64).reshape(-1)
            m = evaluate_counterfactual(sample.reshape(-1, sample.shape[-1]), cf.reshape(-1, sample.shape[-1]),
                                        model=model_fn, target_class=target, reference_data=ctx.reference_data)
            records.append({
                **rec, "pred_cf": int(np.argmax(s)), "validity": m["validity"],
                "confidence": float(np.exp(s - s.max()).max() / np.exp(s - s.max()).sum()),
                "l2_norm": m["l2_distance"], "normalized_distance": m["normalized_distance"],
                "sparsity_pct": m["sparsity"], "keane_compactness": m["keane_compactness"],
                "range_validity": m.get("range_validity", np.nan), "autocorr": m["autocorr_preservation"],
                "temporal_consistency": m["temporal_consistency"],
            })
    return pd.DataFrame(records)


VALID_ONLY = ["l2_norm", "normalized_distance", "n_components_changed", "sparsity_pct", "keane_compactness",
              "range_validity", "autocorr", "temporal_consistency", "confidence"]


def summarize(df: pd.DataFrame, key: str, order: list, component_sparsity: bool = False) -> pd.DataFrame:
    """Validity, time and errors over all queries; every other metric over the
    valid counterfactuals only (a failed search sits close to the query by
    construction, so averaging it in would reward failure).

    ``composite_score = mean(validity_rate, 1/(1+normalized_distance_mean), sparsity_term)``
    where ``sparsity_term`` is ``1/(1+n_components_changed_mean)`` with
    ``component_sparsity`` (CoDec-only ablation), else ``sparsity_mean``."""
    g = df.groupby(key)
    summary = pd.DataFrame({
        "n_total": g.size(), "validity_rate": g["validity"].mean(), "elapsed_mean": g["elapsed"].mean(),
        "n_errors": g["error"].apply(lambda s: s.notna().sum()),
    })
    valid = df[df["validity"] == 1.0].groupby(key)
    for col in VALID_ONLY:
        if col in df:
            name = {"sparsity_pct": "sparsity_mean", "autocorr": "autocorr_mean"}.get(col, f"{col}_mean")
            summary[name] = valid[col].mean()
    # a column is missing when no query of any method produced a valid CF
    sparsity = (1 / (1 + summary.get("n_components_changed_mean", np.nan)) if component_sparsity
                else summary.get("sparsity_mean", np.nan))
    summary["composite_score"] = (summary["validity_rate"] + 1 / (1 + summary.get("normalized_distance_mean", np.nan))
                                  + sparsity) / 3
    summary = summary.reset_index()
    summary[key] = pd.Categorical(summary[key], [o for o in order if o in set(summary[key])], ordered=True)
    return summary.sort_values(key).reset_index(drop=True)


def plot_bars(summary: pd.DataFrame, key: str, colors: dict, title: str, path: str) -> None:
    panels = [("validity_rate", "Validity ↑", (0, 1.05)), ("normalized_distance_mean", "Norm. distance ↓ (valid)", None),
              ("sparsity_mean", "Unchanged points ↑ (valid)", (0, 1.05)), ("elapsed_mean", "Time ↓ (s)", None),
              ("composite_score", "Composite ↑", (0, 1.05))]
    names = summary[key].astype(str).tolist()
    fig, axes = plt.subplots(1, len(panels), figsize=(max(5.0, 0.55 * len(names)) * len(panels), 4.5))
    fig.suptitle(title, fontsize=18, y=1.05)
    for ax, (col, label, ylim) in zip(axes, panels):
        ax.bar(names, summary[col], color=[colors.get(n, "#999999") for n in names])
        ax.set_title(label)
        if ylim:
            ax.set_ylim(*ylim)
        ax.tick_params(axis="x", rotation=35)
        for t in ax.get_xticklabels():
            t.set_ha("right")
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def save(ctx: Context, results: pd.DataFrame, summary: pd.DataFrame, key: str, colors: dict, title: str) -> None:
    results.insert(0, "dataset", ctx.dataset)
    results.insert(1, "seed", ctx.seed)
    results.to_csv(os.path.join(ctx.out_dir, "results.csv"), index=False)
    summary.insert(0, "dataset", ctx.dataset)
    summary.insert(1, "seed", ctx.seed)
    summary["classifier_macro_f1"] = ctx.macro_f1
    summary.to_csv(os.path.join(ctx.out_dir, "summary.csv"), index=False)
    plot_bars(summary, key, colors, title, os.path.join(ctx.out_dir, "bar_metrics.png"))
    print(summary.drop(columns=["dataset", "seed"]).to_string(index=False))
    print(f"\nSaved results to {ctx.out_dir}")
