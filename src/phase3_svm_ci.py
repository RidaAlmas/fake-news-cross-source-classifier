"""Phase 3: linear SVM, bootstrap confidence intervals, and a training-size check.

Run from the project root:  python src/phase3_svm_ci.py
Reuses the split/score/threshold code from phase2_baselines.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from phase2_baselines import DATA, TESTS, best_threshold, score, split

RESULTS = Path("results")
SEEDS = list(range(10))
N_BOOT = 200
C_GRIDS = {"tfidf_lr": [0.1, 1, 10], "tfidf_svm": [0.01, 0.1, 1]}
KINDS = ["tfidf_lr", "tfidf_svm"]
MODELS = ["majority", "random", "tfidf_lr", "tfidf_svm"]
BOOT_METRICS = ["macro_f1", "fake_precision", "fake_recall", "roc_auc"]
TEST_NAME = {(s, t): n for n, s, t in TESTS}


def make_model(kind, C):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    if kind == "tfidf_lr":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=1000)
    else:
        clf = LinearSVC(C=C, class_weight="balanced")
    return make_pipeline(vec, clf)


def predict_scores(model, kind, texts):
    """Scores between 0 and 1. For the SVM we squash its distance-to-the-line
    with a sigmoid; that keeps the ranking (ROC-AUC) unchanged."""
    if kind == "tfidf_lr":
        return model.predict_proba(texts)[:, 1]
    return 1 / (1 + np.exp(-model.decision_function(texts)))


def fit_best(kind, train, val):
    """Pick C and the threshold on the SOURCE validation split only."""
    best = None
    for C in C_GRIDS[kind]:
        model = make_model(kind, C)
        model.fit(train["title"], train["label"])
        pv = predict_scores(model, kind, val["title"])
        thr = best_threshold(val["label"].values, pv)
        val_f1 = score(val["label"].values, pv, thr)["macro_f1"]
        if best is None or val_f1 > best["val_f1"]:
            best = {"val_f1": val_f1, "C": C, "thr": thr, "model": model}
    return best


def boot_metrics(y, prob, thr, rng, n_boot):
    """Resample the test set with replacement and recompute four metrics."""
    pred = (prob >= thr).astype(int)
    n = len(y)
    out = np.zeros((n_boot, 4))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, pb, qb = y[idx], prob[idx], pred[idx]
        tp = int(((qb == 1) & (yb == 1)).sum())
        fp = int(((qb == 1) & (yb == 0)).sum())
        fn = int(((qb == 0) & (yb == 1)).sum())
        tn = int(((qb == 0) & (yb == 0)).sum())
        f1_fake = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_real = 2 * tn / (2 * tn + fn + fp) if (2 * tn + fn + fp) else 0.0
        out[b] = [
            (f1_fake + f1_real) / 2,
            tp / (tp + fp) if (tp + fp) else 0.0,
            tp / (tp + fn) if (tp + fn) else 0.0,
            roc_auc_score(yb, pb),
        ]
    return out


def evaluate(rows, boots, seed, test_name, model, y, prob, thr, rng, extra=None):
    s = score(y, prob, thr)
    rows.append({"seed": seed, "test": test_name, "model": model,
                 "n_test": len(y), "threshold": round(float(thr), 2),
                 **s, **(extra or {})})
    boots.setdefault((test_name, model), []).append(
        boot_metrics(y, prob, thr, rng, N_BOOT))


def subsample(train, n, fake_share, seed):
    n_fake = int(round(n * fake_share))
    fake = train[train["label"] == 1].sample(n_fake, random_state=seed)
    real = train[train["label"] == 0].sample(n - n_fake, random_state=seed)
    return pd.concat([fake, real])


def fmt(mean, lo, hi):
    return f"{mean:.3f} [{lo:.3f}, {hi:.3f}]"


def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    rows, boots, size_rows = [], {}, []

    for seed in SEEDS:
        rng = np.random.default_rng(1000 + seed)
        splits = {ds: split(df[df["dataset"] == ds], seed)
                  for ds in ["politifact", "gossipcop"]}

        for src in ["politifact", "gossipcop"]:
            other = "gossipcop" if src == "politifact" else "politifact"
            train, val, test_same = splits[src]
            targets = {src: test_same, other: df[df["dataset"] == other]}
            fitted = {k: fit_best(k, train, val) for k in KINDS}

            for tgt, test in targets.items():
                name = TEST_NAME[(src, tgt)]
                y = test["label"].values
                evaluate(rows, boots, seed, name, "majority",
                         y, np.zeros(len(y)), 0.5, rng)
                evaluate(rows, boots, seed, name, "random", y,
                         rng.random(len(y)), 1 - train["label"].mean(), rng)
                for kind in KINDS:
                    b = fitted[kind]
                    prob = predict_scores(b["model"], kind, test["title"])
                    evaluate(rows, boots, seed, name, kind, y, prob,
                             b["thr"], rng, {"C": b["C"]})

        # ---- Size check: GossipCop -> GossipCop with a PolitiFact-sized training set ----
        pf_train, _, _ = splits["politifact"]
        gc_train, gc_val, gc_test = splits["gossipcop"]
        n_small = len(pf_train)
        variants = {
            "natural_23pct_fake": gc_train["label"].mean(),
            "matched_43pct_fake": pf_train["label"].mean(),
        }
        for vname, share in variants.items():
            small = subsample(gc_train, n_small, share, seed)
            for kind in KINDS:
                b = fit_best(kind, small, gc_val)
                prob = predict_scores(b["model"], kind, gc_test["title"])
                s = score(gc_test["label"].values, prob, b["thr"])
                size_rows.append({"seed": seed, "variant": vname, "model": kind,
                                  "n_train": n_small, **s})

        print(f"seed {seed} done")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "phase3_results.csv", index=False)
    size = pd.DataFrame(size_rows)
    size.to_csv(RESULTS / "phase3_size_control.csv", index=False)

    # ---- Summary with bootstrap intervals ----
    summary = []
    for test_name, _, _ in TESTS:
        for model in MODELS:
            sub = res[(res["test"] == test_name) & (res["model"] == model)]
            pooled = np.vstack(boots[(test_name, model)])
            lo = np.percentile(pooled, 2.5, axis=0)
            hi = np.percentile(pooled, 97.5, axis=0)
            row = {"test": test_name, "model": model,
                   "n_test": int(sub["n_test"].iloc[0]),
                   "test_fake_share": sub["n_test"].iloc[0] and None}
            for j, m in enumerate(BOOT_METRICS):
                row[m + "_mean"] = sub[m].mean()
                row[m + "_lo"] = lo[j]
                row[m + "_hi"] = hi[j]
            for m in ["balanced_acc", "pr_auc"]:
                row[m + "_mean"] = sub[m].mean()
            summary.append(row)
    summ = pd.DataFrame(summary).drop(columns=["test_fake_share"])
    summ.to_csv(RESULTS / "phase3_summary.csv", index=False)

    print(f"\n=== Mean over {len(SEEDS)} splits [95% bootstrap interval] ===")
    for test_name, _, _ in TESTS:
        s = summ[summ["test"] == test_name]
        print(f"\n{test_name}  (test size ~{s['n_test'].iloc[0]})")
        show = pd.DataFrame({"model": s["model"].values})
        for m in BOOT_METRICS:
            show[m] = [fmt(a, b, c) for a, b, c in
                       zip(s[m + "_mean"], s[m + "_lo"], s[m + "_hi"])]
        print(show.to_string(index=False))

    print("\n=== Gap: same-source minus cross-source (mean over splits) ===")
    for kind in KINDS:
        for m in ["macro_f1", "roc_auc"]:
            def g(t):
                return summ[(summ["test"] == t) & (summ["model"] == kind)][m + "_mean"].iloc[0]
            print(f"{kind:10s} {m:9s}  PF->PF minus PF->GC = {g('PF -> PF') - g('PF -> GC'):.3f}"
                  f"   GC->GC minus GC->PF = {g('GC -> GC') - g('GC -> PF'):.3f}")

    print("\n=== Size check: GossipCop -> GossipCop with a PolitiFact-sized training set ===")
    print("(compare with the full-size GC -> GC and with PF -> GC above)")
    out = []
    for (vname, kind), g in size.groupby(["variant", "model"]):
        out.append({"variant": vname, "model": kind,
                    "n_train": int(g["n_train"].iloc[0]),
                    "macro_f1": f"{g['macro_f1'].mean():.3f}+/-{g['macro_f1'].std():.3f}",
                    "roc_auc": f"{g['roc_auc'].mean():.3f}+/-{g['roc_auc'].std():.3f}",
                    "fake_precision": f"{g['fake_precision'].mean():.3f}",
                    "fake_recall": f"{g['fake_recall'].mean():.3f}"})
    print(pd.DataFrame(out).to_string(index=False))

    print("\nSaved: results/phase3_results.csv, phase3_summary.csv, phase3_size_control.csv")


if __name__ == "__main__":
    main() 