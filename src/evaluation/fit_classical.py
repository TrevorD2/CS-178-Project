"""
    python -m src.evaluation.fit_classical --init   # writes any MISSING configs/classical/*.yaml
    python -m src.evaluation.fit_classical          # fit everything, save winners
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import yaml
from sklearn.linear_model import LogisticRegression

from src.dataset import load_data
from src.models.classical import KNNClassifier, NearestCentroidClassifier, _ClassicalClassifier

CFG_DIR = Path("configs/classical")
OUT_DIR = Path("output/classical")
RES_DIR = Path("results")

DEFAULTS = {
    "knn_k1": {"model": "KNN", "family": "knn", "params": {"k": 1}},
    "knn_k5": {"model": "KNN", "family": "knn", "params": {"k": 5}},
    "knn_k10": {"model": "KNN", "family": "knn", "params": {"k": 10}},
    "knn_k20": {"model": "KNN", "family": "knn", "params": {"k": 20}},
    "centroid": {"model": "NearestCentroid", "family": "centroid", "params": {}},
    "logreg_C0.01": {"model": "LogisticRegression", "family": "logreg", "params": {"C": 0.01, "max_iter": 1000}},
    "logreg_C0.1": {"model": "LogisticRegression", "family": "logreg", "params": {"C": 0.1, "max_iter": 1000}},
    "logreg_C1": {"model": "LogisticRegression", "family": "logreg", "params": {"C": 1.0, "max_iter": 1000}},
}


def build(cfg):
    p = cfg.get("params") or {}
    if cfg["model"] == "KNN":
        return KNNClassifier(**p)
    if cfg["model"] == "NearestCentroid":
        return NearestCentroidClassifier()
    if cfg["model"] == "LogisticRegression":
        return _ClassicalClassifier(LogisticRegression(**p))
    raise ValueError(f"unknown model {cfg['model']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", action="store_true", help="write missing default YAML configs and exit")
    args = ap.parse_args()

    if args.init:
        CFG_DIR.mkdir(parents=True, exist_ok=True)
        for name, cfg in DEFAULTS.items():
            path = CFG_DIR / f"{name}.yaml"
            if path.exists():
                continue  # never overwrite your edits
            with open(path, "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"Configs ready in {CFG_DIR}/")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(exist_ok=True)
    (X_tr, y_tr), (X_va, y_va), _ = load_data(Path("data"))  # test split ignored

    rows, best = [], {}  # best[family] = (val_acc, clf, name)
    for path in sorted(CFG_DIR.glob("*.yaml")):
        with open(path) as f:
            cfg = yaml.safe_load(f)
        name, fam = path.stem, cfg["family"]

        t0 = time.time()
        clf = build(cfg).fit(X_tr, y_tr)
        val_acc = float((clf.predict(X_va) == y_va).mean())
        train_acc = float((clf.predict(X_tr) == y_tr).mean())
        secs = round(time.time() - t0, 1)

        rows.append({"name": name, "family": fam, "params": cfg.get("params"),
                     "train_acc": train_acc, "val_acc": val_acc, "seconds": secs})
        print(f"{name:14s} val={val_acc:.4f} train={train_acc:.4f} ({secs}s)")

        if fam not in best or val_acc > best[fam][0]:
            best[fam] = (val_acc, clf, name)

    for fam, (acc, clf, name) in best.items():
        joblib.dump(clf.estimator, OUT_DIR / f"{fam}.joblib")  # bare sklearn model (wrapper isn't picklable)
        print(f"WINNER {fam}: {name} (val {acc:.4f}) -> {OUT_DIR / (fam + '.joblib')}")

    with open(RES_DIR / "classical_val.json", "w") as f:
        json.dump({"rows": rows, "winners": {k: v[2] for k, v in best.items()}}, f, indent=2)


if __name__ == "__main__":
    main()