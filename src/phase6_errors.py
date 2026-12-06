"""Phase 6: error analysis for TF-IDF + logistic regression (seed 0 split).

Run from the project root:  python src/phase6_errors.py
Needs results from the same code as Phase 2 (re-trains the models, about a minute).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from phase2_baselines import DATA, TESTS, split
from phase3_svm_ci import fit_best, predict_scores

RESULTS = Path("results")
PRED_OUT = Path("data/processed/phase6_predictions.csv")   # big, not committed
SAMPLE_OUT = RESULTS / "phase6_error_sample.csv"           # small, you tag it
SEED = 0
N_PER_TYPE = 25   # errors of each kind to export per test
SHOW = 5          # most confident mistakes to print per kind
OUTCOMES = ["TP", "FP", "FN", "TN"]


def safe(text):
    """Make text printable in Command Prompt."""
    return str(text).encode("ascii", "replace").decode()


def title_features(titles):
    t = titles.astype(str)
    return pd.DataFrame({
        "words": t.str.split().str.len(),
        "has_digit": t.str.contains(r"\d"),
        "has_quote": t.str.contains(r"[\"\u201c\u201d]|(?:^|\s)['\u2018]\w"),
        "has_colon": t.str.contains(":"),
        "has_allcaps": t.str.contains(r"\b[A-Z]{3,}\b"),
    })


def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    df["domain"] = df["domain"].fillna("")
    df["title"] = df["title"].astype(str)

    splits = {ds: split(df[df["dataset"] == ds], SEED)
              for ds in ["politifact", "gossipcop"]}
    fitted = {ds: fit_best("tfidf_lr", splits[ds][0], splits[ds][1])
              for ds in splits}

    frames = []
    for test_name, src, tgt in TESTS:
        test = splits[tgt][2] if src == tgt else df[df["dataset"] == tgt]
        b = fitted[src]
        prob = predict_scores(b["model"], "tfidf_lr", test["title"])
        out = test[["id", "dataset", "label", "title", "domain"]].copy()
        out["test"] = test_name
        out["prob"] = prob
        out["pred"] = (prob >= b["thr"]).astype(int)
        out["outcome"] = np.select(
            [(out["pred"] == 1) & (out["label"] == 1),
             (out["pred"] == 0) & (out["label"] == 0),
             (out["pred"] == 1) & (out["label"] == 0)],
            ["TP", "TN", "FP"], default="FN")
        frames.append(out)
    pred = pd.concat(frames, ignore_index=True)
    PRED_OUT.parent.mkdir(parents=True, exist_ok=True)
    pred.to_csv(PRED_OUT, index=False)

    names = [t[0] for t in TESTS]

    # ---- 1. Outcome counts ----
    print("=== Outcomes (seed 0, TF-IDF + logistic regression) ===")
    print("TP = fake caught, FN = fake missed, FP = real flagged as fake, TN = real passed")
    counts = pred.groupby(["test", "outcome"]).size().unstack(fill_value=0)
    counts = counts.reindex(index=names, columns=OUTCOMES, fill_value=0)
    print(counts.to_string())

    # ---- 2. What headlines look like, by outcome ----
    pred = pd.concat([pred, title_features(pred["title"])], axis=1)
    print("\n=== Simple headline features by outcome (share of headlines, or average) ===")
    for name in names:
        sub = pred[pred["test"] == name]
        tab = sub.groupby("outcome").agg(
            n=("words", "size"), avg_words=("words", "mean"),
            digit=("has_digit", "mean"), quote=("has_quote", "mean"),
            colon=("has_colon", "mean"), allcaps=("has_allcaps", "mean")).round(2)
        print(f"\n{name}")
        print(tab.reindex(OUTCOMES).to_string())

    # ---- 3. Does the score rank headlines? ----
    print("\n=== Does the model's score mean anything? ===")
    print("Headlines sorted by score and cut into 5 equal groups (1 = least fake-like,")
    print("5 = most fake-like). Numbers = share of that group really labeled fake.")
    for name in names:
        sub = pred[pred["test"] == name].copy()
        sub["group"] = pd.qcut(sub["prob"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
        tab = sub.groupby("group", observed=True)["label"].mean().round(3)
        print(f"\n{name}   (overall fake share {sub['label'].mean():.3f})")
        print("group:      " + "  ".join(f"{g:>5}" for g in tab.index))
        print("fake share: " + "  ".join(f"{v:>5.3f}" for v in tab.values))

    # ---- 4. Most confident mistakes ----
    print("\n=== Most confident mistakes (read these) ===")
    for name in names:
        sub = pred[pred["test"] == name]
        fp = sub[sub["outcome"] == "FP"].nlargest(SHOW, "prob")
        fn = sub[sub["outcome"] == "FN"].nsmallest(SHOW, "prob")
        print(f"\n{name}: labeled REAL, model most sure it was FAKE")
        for _, r in fp.iterrows():
            print(f"  {r['prob']:.2f}  {safe(r['title'])[:90]}")
        print(f"{name}: labeled FAKE, model most sure it was REAL")
        for _, r in fn.iterrows():
            print(f"  {r['prob']:.2f}  {safe(r['title'])[:90]}")

    # ---- 5. Export a sample to tag by hand (never overwrite your tags) ----
    if SAMPLE_OUT.exists():
        print(f"\n{SAMPLE_OUT} already exists, so it was NOT overwritten (your tags are safe).")
    else:
        parts = []
        for name in names:
            sub = pred[pred["test"] == name]
            for outcome in ["FP", "FN"]:
                e = sub[sub["outcome"] == outcome]
                parts.append(e.sample(min(N_PER_TYPE, len(e)), random_state=SEED))
        sample = pd.concat(parts)[["test", "outcome", "id", "label", "prob", "title", "domain"]]
        sample["prob"] = sample["prob"].round(3)
        sample["my_tag"] = ""
        sample["my_notes"] = ""
        sample.to_csv(SAMPLE_OUT, index=False, encoding="utf-8-sig")
        print(f"\nSaved {len(sample)} errors to tag by hand: {SAMPLE_OUT}")

    print("Saved all predictions to data/processed/phase6_predictions.csv (not committed)")


if __name__ == "__main__":
    main()