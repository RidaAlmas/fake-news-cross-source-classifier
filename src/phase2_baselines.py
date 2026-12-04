"""Phase 2: baselines and TF-IDF + logistic regression on the four tests.

Run from the project root:  python src/phase2_baselines.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to a file, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA = Path("data/processed/headlines_clean.csv")
RESULTS = Path("results")
SEEDS = [0, 1, 2, 3, 4]
C_GRID = [0.1, 1, 10]
THRESHOLDS = np.arange(0.05, 0.96, 0.01)

# (name, source dataset, target dataset)
TESTS = [
    ("PF -> PF", "politifact", "politifact"),
    ("GC -> GC", "gossipcop", "gossipcop"),
    ("PF -> GC", "politifact", "gossipcop"),
    ("GC -> PF", "gossipcop", "politifact"),
]
MODELS = ["majority", "random", "tfidf_lr"]
METRICS = ["macro_f1", "fake_precision", "fake_recall",
           "balanced_acc", "roc_auc", "pr_auc"]


def split(df, seed):
    """Stratified 70/15/15 train/validation/test split."""
    train, rest = train_test_split(
        df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return train, val, test


def score(y, prob, thr):
    """All metrics for one set of predictions. Fake = 1 is the 'positive' class."""
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "macro_f1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
        "fake_precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "fake_recall": recall_score(y, pred, pos_label=1, zero_division=0),
        "balanced_acc": balanced_accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def best_threshold(y, prob):
    """Threshold with the best macro-F1 on the given (validation) data."""
    best_thr, best_f1 = 0.5, -1.0
    for thr in THRESHOLDS:
        pred = (prob >= thr).astype(int)
        f1 = f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = thr, f1
    return best_thr


def fit_tfidf_lr(train, val):
    """Choose C and the threshold using the SOURCE validation split only."""
    best = None
    for C in C_GRID:
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                            sublinear_tf=True, lowercase=True),
            LogisticRegression(C=C, class_weight="balanced", max_iter=1000),
        )
        model.fit(train["title"], train["label"])
        pv = model.predict_proba(val["title"])[:, 1]
        thr = best_threshold(val["label"].values, pv)
        val_f1 = score(val["label"].values, pv, thr)["macro_f1"]
        if best is None or val_f1 > best["val_f1"]:
            best = {"val_f1": val_f1, "C": C, "thr": thr, "model": model}
    return best


def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    rows = []

    for seed in SEEDS:
        splits = {ds: split(df[df["dataset"] == ds], seed)
                  for ds in ["politifact", "gossipcop"]}

        for test_name, src, tgt in TESTS:
            train, val, _ = splits[src]
            # Same-source: held-out test split. Cross-source: ALL of the other dataset.
            test = splits[tgt][2] if src == tgt else df[df["dataset"] == tgt]
            y = test["label"].values
            train_fake_share = train["label"].mean()
            rng = np.random.default_rng(seed)

            common = {"seed": seed, "test": test_name, "n_test": len(test),
                      "test_fake_share": round(float(y.mean()), 3)}

            # Baseline 1: always predict "real"
            rows.append({**common, "model": "majority",
                         **score(y, np.zeros(len(y)), 0.5)})

            # Baseline 2: random guess at the training fake rate
            rows.append({**common, "model": "random",
                         **score(y, rng.random(len(y)), 1 - train_fake_share)})

            # TF-IDF + logistic regression
            best = fit_tfidf_lr(train, val)
            prob = best["model"].predict_proba(test["title"])[:, 1]
            rows.append({**common, "model": "tfidf_lr", "C": best["C"],
                         "threshold": round(float(best["thr"]), 2),
                         **score(y, prob, best["thr"])})

        print(f"seed {seed} done")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "phase2_results.csv", index=False)

    # ---- Summary: mean +/- std over seeds ----
    summary_rows = []
    for test_name, _, _ in TESTS:
        for model in MODELS:
            sub = res[(res["test"] == test_name) & (res["model"] == model)]
            row = {"test": test_name, "model": model,
                   "n_test": int(sub["n_test"].iloc[0]),
                   "test_fake_share": sub["test_fake_share"].mean()}
            for m in METRICS:
                row[m + "_mean"] = sub[m].mean()
                row[m + "_std"] = sub[m].std()
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "phase2_summary.csv", index=False)

    print("\n=== Results: mean +/- std over", len(SEEDS), "random splits ===")
    for test_name, _, _ in TESTS:
        s = summary[summary["test"] == test_name]
        print(f"\n{test_name}   (test size ~{s['n_test'].iloc[0]}, "
              f"fake share {s['test_fake_share'].iloc[0]:.2f})")
        show = pd.DataFrame({"model": s["model"].values})
        for m in METRICS:
            show[m] = [f"{a:.3f}+/-{b:.3f}"
                       for a, b in zip(s[m + "_mean"], s[m + "_std"])]
        print(show.to_string(index=False))

    # ---- Confusion matrices for the logistic regression (counts summed over seeds) ----
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (test_name, _, _) in zip(axes, TESTS):
        s = res[(res["test"] == test_name) & (res["model"] == "tfidf_lr")]
        tn, fp, fn, tp = (int(s[c].sum()) for c in ["tn", "fp", "fn", "tp"])
        cm = np.array([[tn, fp], [fn, tp]])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, vmin=0, vmax=1, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{pct[i, j] * 100:.0f}%\n({cm[i, j]})",
                        ha="center", va="center")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["pred real", "pred fake"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["true real", "true fake"])
        ax.set_title(test_name)
    fig.suptitle("TF-IDF + LR confusion matrices (row %, counts summed over runs)")
    fig.tight_layout()
    fig.savefig(RESULTS / "phase2_confusion_lr.png", dpi=150)

    print("\nSaved: results/phase2_results.csv, phase2_summary.csv, phase2_confusion_lr.png")


if __name__ == "__main__":
    main()