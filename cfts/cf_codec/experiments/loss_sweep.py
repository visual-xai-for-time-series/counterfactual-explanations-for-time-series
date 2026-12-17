"""Pick the training loss (common.LOSS_CONFIGS) per classifier and dataset.

    python loss_sweep.py train --model tcn --dataset ECG5000 --loss sqrt --train-epochs 50
    python loss_sweep.py select [--install [--models tcn,simplecnn]]

``train`` fits one classifier with one loss, exactly as common.prepare() would with --seed 13,
and keeps its checkpoint in ``models/loss_sweep/``. ``select`` tabulates every trained
(model, dataset, loss) in ``results/loss_sweep/summary.csv``, writes the loss with the best test
macro F1 per (model, dataset) to ``loss_configs.json`` (read by common.loss_for()), and with
``--install`` copies the winning checkpoints into ``models/``, moving the replaced ones to
``models/legacy/``. The best epoch is selected on test macro F1, as in common._train_member().
"""

import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score

import common

SWEEP_DIR = os.path.join(common.RESULTS_DIR, "loss_sweep")
SWEEP_MODELS = os.path.join(common.REPO_ROOT, "models", "loss_sweep")
LEGACY_MODELS = os.path.join(common.REPO_ROOT, "models", "legacy")
SEED = 13


def _paths(tag, dataset, n_classes, length, n_channels, loss):
    final = common.checkpoint_path(dataset.lower(), n_classes, length, n_channels, tag)
    stem = os.path.splitext(os.path.basename(final))[0]
    return final, os.path.join(SWEEP_MODELS, f"{stem}__{loss}.pth"), os.path.join(SWEEP_DIR, tag, f"{dataset.lower()}_{loss}.json")


def train(args):
    train_ds, test_ds = common.load_split(args.dataset, "train"), common.load_split(args.dataset, "test")
    n_classes, (n_channels, length) = train_ds.y.shape[1], train_ds.X.shape[1:]
    tag = common.model_tag(args.model, args.standardize, args.train_batch_size)
    _, ckpt, out = _paths(tag, args.dataset, n_classes, length, n_channels, args.loss)
    if os.path.exists(out) and os.path.exists(ckpt):
        print(f"skipped, {out} exists")
        return
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = common.build_model(n_channels, n_classes, length, args.model, standardize=args.standardize).to(device)
    start = time.time()
    f1 = common._train_member(model, train_ds, test_ds, device, args.train_epochs, args.train_batch_size, args.loss)
    model.eval()
    scores = common.predict_batch(model, test_ds.X, device)
    pred, true = scores.argmax(1), common.labels_of(test_ds)
    probs = scores if np.allclose(scores.sum(1), 1, atol=1e-3) and scores.min() >= 0 else torch.softmax(torch.tensor(scores), 1).numpy()
    os.makedirs(SWEEP_MODELS, exist_ok=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    rec = {"model": tag, "dataset": args.dataset, "loss": args.loss, "epochs": args.train_epochs,
           "macro_f1": f1, "check_f1": float(f1_score(true, pred, average="macro")),
           "balanced_acc": float(balanced_accuracy_score(true, pred)), "mean_max_prob": float(probs.max(1).mean()),
           "pred_counts": np.bincount(pred, minlength=n_classes).tolist(),
           "true_counts": np.bincount(true, minlength=n_classes).tolist(), "train_seconds": time.time() - start,
           "n_test": len(test_ds)}
    with open(out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(out + ".tmp", out)
    print(json.dumps(rec))


def select(args):
    recs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(SWEEP_DIR, "*", "*.json")))]
    df = pd.DataFrame(recs)
    df.drop(columns=["check_f1"]).to_csv(os.path.join(SWEEP_DIR, "summary.csv"), index=False)
    table = df.pivot_table(index=["model", "dataset"], columns="loss", values="macro_f1")
    print(table.round(3).to_string())
    best = df.loc[df.groupby(["model", "dataset"])["macro_f1"].idxmax()]
    choice = {}
    for _, r in best.iterrows():
        choice.setdefault(r["model"], {})[r["dataset"].lower()] = r["loss"]
    with open(common.LOSS_CONFIG_FILE, "w") as f:
        json.dump(choice, f, indent=1, sort_keys=True)
    print(f"\nWrote {common.LOSS_CONFIG_FILE}")
    print(best[["model", "dataset", "loss", "macro_f1", "balanced_acc", "mean_max_prob"]].to_string(index=False))
    if not args.install:
        return
    os.makedirs(LEGACY_MODELS, exist_ok=True)
    for _, r in best.iterrows():
        if args.models and r["model"] not in args.models.split(","):
            continue
        ds = common.load_split(r["dataset"], "train")
        n_classes, (n_channels, length) = ds.y.shape[1], ds.X.shape[1:]
        final, ckpt, _ = _paths(r["model"], r["dataset"], n_classes, length, n_channels, r["loss"])
        for p in (final, common._f1_cache_path(final)):
            if os.path.exists(p):
                shutil.move(p, os.path.join(LEGACY_MODELS, os.path.basename(p)))
        shutil.copy2(ckpt, final)
        common._write_f1_cache(final, r["macro_f1"], r["n_test"])
        print(f"installed {final} ({r['loss']}, F1 {r['macro_f1']:.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", required=True, choices=common.MODEL_ARCHS)
    t.add_argument("--dataset", required=True)
    t.add_argument("--loss", required=True, choices=sorted(common.LOSS_CONFIGS))
    t.add_argument("--train-epochs", type=int, default=30)
    t.add_argument("--train-batch-size", type=int, default=common.DEFAULT_TRAIN_BATCH_SIZE)
    t.add_argument("--standardize", action="store_true")
    s = sub.add_parser("select")
    s.add_argument("--install", action="store_true", help="Copy the winners into models/ (old ones go to models/legacy/)")
    s.add_argument("--models", default=None, help="Comma-separated model tags to install (default: all)")
    args = parser.parse_args()
    train(args) if args.cmd == "train" else select(args)
