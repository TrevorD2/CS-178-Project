"""
Some examples:
    python -m src.evaluation.run_final_eval                 # all models, TEST set
    python -m src.evaluation.run_final_eval vit resnet      # only these output/ folders
    python -m src.evaluation.run_final_eval --split val     # sanity check
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

import src.models as models
from src.dataset import get_dataloaders, load_data

from src.models.classical import _ClassicalClassifier

from .error_analysis import (
    confusion_matrix,
    error_overlap,
    get_misclassified,
    per_class_accuracy,
    plot_confusion_matrix,
    plot_misclassified,
)
from .eval import evaluate

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]
OUT = Path("output")
RES = Path("results")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_nn(folder: Path):
    """Build the model from its saved config and load its weights."""
    cfg_path = next(folder.glob("*_config.yaml"))
    pth_path = next(folder.glob("*.pth"))

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    model = getattr(models, cfg["model"])(**cfg["params"])
    model.load_state_dict(torch.load(pth_path, map_location=device))

    return model.to(device)


def collect_candidates(names):
    cands = {}  # name -> (model_or_callable, n_params or None)
    for d in sorted(p for p in OUT.iterdir() if p.is_dir() and p.name != "classical"):
        if names and d.name not in names:
            continue
        model = load_nn(d)
        cands[d.name] = (model, sum(p.numel() for p in model.parameters()))
        
    classical_dir = OUT / "classical"
    if classical_dir.exists():
        for f in sorted(classical_dir.glob("*.joblib")):
            if names and f.stem not in names:
                continue
            cands[f.stem] = (_ClassicalClassifier(joblib.load(f)), None)

    return cands


def main():
    # Parsing command line arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="output/ folder names (default: all)")
    ap.add_argument("--split", choices=["test", "val"], default="test")
    args = ap.parse_args()

    # Loading the dataset (which is test, val is for testing purposes)
    RES.mkdir(exist_ok=True)
    _, valid, test = load_data(Path("data"))
    X, y_true = test if args.split == "test" else valid
    _, val_loader, test_loader = get_dataloaders()
    loader = test_loader if args.split == "test" else val_loader

    # Collecting the models
    cands = collect_candidates(set(args.names))
    print(f"Evaluating on {args.split.upper()}: {list(cands)}")

    # Evaluation
    summary, all_preds = {}, {}
    for name, (model, n_params) in cands.items():
        r = evaluate(model, loader, device)
        preds, labels = np.asarray(r["preds"]), np.asarray(r["labels"])
        # guard: loader order must match the raw arrays (shuffle=False)
        assert (labels == y_true).all(), "loader order != raw array order"

        cm = confusion_matrix(preds, labels)
        pca = per_class_accuracy(cm)
        all_preds[name] = preds
        summary[name] = {
            "params": n_params,
            "accuracy": r["accuracy"],
            "loss": r["loss"],
            "per_class_acc": dict(zip(CLASSES, pca.round(4).tolist())),
        }
        
        np.save(RES / f"preds_{name}_{args.split}.npy", preds)
        fig = plot_confusion_matrix(cm, CLASSES, title=f"{name}: confusion matrix ({args.split} set)")
        fig.savefig(RES / f"cm_{name}_{args.split}.png", dpi=200)
        plt.close(fig)
        loss_s = "n/a" if r["loss"] is None else f"{r['loss']:.4f}"
        print(f"{name:12s} acc={r['accuracy']:.4f} loss={loss_s} params={n_params}")

    # misclassified grid for the best model
    best = max(summary, key=lambda k: summary[k]["accuracy"])
    bad = get_misclassified(all_preds[best], y_true)
    fig = plot_misclassified(
        X, all_preds[best], y_true, bad, CLASSES, n=12, cols=6,
        title=f"{best}: first 12 of {len(bad)} misclassified {args.split} images (T = true, P = predicted)",
    )
    fig.savefig(RES / f"misclassified_{best}_{args.split}.png", dpi=200)
    plt.close(fig)

    # error overlap: fraction of row model's errors that column model also gets wrong
    names = list(all_preds)
    overlap = {a: {b: round(float(error_overlap(all_preds[a], all_preds[b], y_true)), 3)
                   for b in names} for a in names}

    with open(RES / f"summary_{args.split}.json", "w") as f:
        json.dump({"best": best, "models": summary, "error_overlap": overlap}, f, indent=2)
    print(f"\nBest: {best}. Everything saved to {RES}/")


if __name__ == "__main__":
    main()