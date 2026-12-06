"""Phase 7a: train the two demo models and print how the demo zones behave.

Run from the project root:  python src/train_demo_models.py
Models: TF-IDF + logistic regression (same as Phase 2), seed-0 splits.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from phase2_baselines import DATA, split
from phase3_svm_ci import fit_best, predict_scores

MODELS = Path("models")
SEED = 0
MARGIN = 0.15   # design choice: width of the "needs review" band around the threshold
NAMES = {"politifact": "PF", "gossipcop": "GC"}


def zones(p, thr):
    return np.where(p >= thr + MARGIN, "leans fake",
                    np.where(p <= thr - MARGIN, "leans real", "needs review"))


def zone_table(title, y, p, thr):
    z = zones(p, thr)
    rows = []
    for name in ["leans real", "needs review", "leans fake"]:
        m = z == name
        rows.append({"zone": name, "n": int(m.sum()),
                     "share_of_headlines": round(float(m.mean()), 3),
                     "share_labeled_fake": round(float(y[m].mean()), 3) if m.sum() else None})
    print(f"\n{title}   (overall fake share {y.mean():.3f})")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    MODELS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    df["title"] = df["title"].astype(str)

    splits = {ds: split(df[df["dataset"] == ds], SEED) for ds in NAMES}
    saved = {}
    for ds, code in NAMES.items():
        train, val, _ = splits[ds]
        best = fit_best("tfidf_lr", train, val)   # C and threshold chosen on validation
        saved[code] = {"model": best["model"], "threshold": float(best["thr"]),
                       "margin": MARGIN, "C": best["C"],
                       "n_train": len(train), "source": ds}
        print(f"{code}: trained on {len(train)} {ds} headlines, C={best['C']}, "
              f"threshold={best['thr']:.2f}")

    joblib.dump(saved, MODELS / "demo_models.joblib")

    print("\n=== How the demo zones behave (share labeled fake in each zone) ===")
    print(f"'needs review' = score within {MARGIN} of the threshold")
    for ds, code in NAMES.items():
        other = "gossipcop" if ds == "politifact" else "politifact"
        m, thr = saved[code]["model"], saved[code]["threshold"]
        test = splits[ds][2]
        zone_table(f"{code} model on held-out {ds}", test["label"].values,
                   predict_scores(m, "tfidf_lr", test["title"]), thr)
        full = df[df["dataset"] == other]
        zone_table(f"{code} model on ALL {other} (other source)", full["label"].values,
                   predict_scores(m, "tfidf_lr", full["title"]), thr)

    print("\nSaved: models/demo_models.joblib (not committed)")


if __name__ == "__main__":
    main()