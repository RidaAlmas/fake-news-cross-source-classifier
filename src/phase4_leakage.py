"""Phase 4: shortcut checks (website names, publisher text, grouped splits).

Run from the project root:  python src/phase4_leakage.py
Reuses code from phase2_baselines.py and phase3_svm_ci.py.
"""
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from phase2_baselines import DATA, TESTS, best_threshold, score, split
from phase3_svm_ci import fit_best, predict_scores

RESULTS = Path("results")
SEEDS = [0, 1, 2, 3, 4]
DATASETS = ["politifact", "gossipcop"]
METRICS = ["macro_f1", "fake_precision", "fake_recall",
           "balanced_acc", "roc_auc", "pr_auc"]

# Domains that do not identify who published a story
UNKNOWN_PUBLISHER = {"", "archive.org", "facebook.com", "youtube.com",
                     "twitter.com", "instagram.com"}

# Trailing " - Name", " | Name" (also en and em dashes)
SUFFIX_RE = re.compile(r"\s+[-|\u2013\u2014]\s+([^-|\u2013\u2014]{2,40})$")
MIN_SUFFIX_COUNT = 5


def safe(text):
    """Make text printable in Command Prompt."""
    return str(text).encode("ascii", "replace").decode()


# ---------- cleaning publisher text ----------
def get_suffix(title):
    m = SUFFIX_RE.search(title)
    return m.group(1).strip().lower() if m else None


def add_clean_titles(df):
    counts = Counter(s for s in df["title"].map(get_suffix) if isinstance(s, str))
    frequent = {s for s, c in counts.items() if c >= MIN_SUFFIX_COUNT}

    def strip_suffix(title):
        m = SUFFIX_RE.search(title)
        if m and m.group(1).strip().lower() in frequent:
            return title[:m.start()].rstrip()
        return title

    df = df.copy()
    df["title_clean"] = df["title"].map(strip_suffix)
    return df, counts, frequent


# ---------- splits ----------
def grouped_split(df, seed):
    """Train/val/test split where each website is in only one part."""
    df = df.reset_index(drop=True)
    groups = np.where(df["domain"].isin(UNKNOWN_PUBLISHER),
                      "row_" + df["id"].astype(str), df["domain"])
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    folds = [idx for _, idx in sgkf.split(df, df["label"], groups)]
    test = df.iloc[folds[0]]
    val = df.iloc[folds[1]]
    train = df.iloc[np.concatenate(folds[2:])]
    return train, val, test


# ---------- website-only baseline ----------
def fit_domain(train, val, smoothing=2.0):
    prior = train["label"].mean()
    g = train.groupby("domain")["label"].agg(["sum", "count"])
    rate = (g["sum"] + smoothing * prior) / (g["count"] + smoothing)

    def scores(d):
        return d["domain"].map(rate).fillna(prior).values

    thr = best_threshold(val["label"].values, scores(val))
    return scores, thr


def add_row(rows, seed, cond, test_name, model, y, prob, thr):
    rows.append({"seed": seed, "condition": cond, "test": test_name,
                 "model": model, "n_test": len(y),
                 **score(y, prob, thr)})


def run_title_model(rows, seed, cond, splits, df, text_col):
    fitted = {}
    for src in DATASETS:
        train, val, _ = splits[src]
        fitted[src] = fit_best("tfidf_lr", train.assign(title=train[text_col]),
                               val.assign(title=val[text_col]))
    for test_name, src, tgt in TESTS:
        test = splits[tgt][2] if src == tgt else df[df["dataset"] == tgt]
        test = test.assign(title=test[text_col])
        b = fitted[src]
        prob = predict_scores(b["model"], "tfidf_lr", test["title"])
        add_row(rows, seed, cond, test_name, "tfidf_lr",
                test["label"].values, prob, b["thr"])


def run_domain_model(rows, seed, cond, splits, df):
    fitted = {src: fit_domain(splits[src][0], splits[src][1]) for src in DATASETS}
    for test_name, src, tgt in TESTS:
        test = splits[tgt][2] if src == tgt else df[df["dataset"] == tgt]
        scores_fn, thr = fitted[src]
        add_row(rows, seed, cond, test_name, "domain_only",
                test["label"].values, scores_fn(test), thr)


def fmt(g, m):
    return f"{g[m].mean():.3f}+/-{g[m].std():.3f}"


def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    df["domain"] = df["domain"].fillna("")   # empty domains are read back as NaN
    df["title"] = df["title"].astype(str)
    df, counts, frequent = add_clean_titles(df)

    # ---- report what the cleaning did ----
    changed = df["title_clean"] != df["title"]
    print("=== Publisher text removed from titles ===")
    for ds in DATASETS:
        for label, name in [(1, "fake"), (0, "real")]:
            m = (df["dataset"] == ds) & (df["label"] == label)
            print(f"{ds} {name}: {changed[m].mean() * 100:.1f}% of titles changed "
                  f"({int(changed[m].sum())} of {int(m.sum())})")
    print("Most common stripped endings (check these look like site names):")
    top = [(s, c) for s, c in counts.most_common(40) if s in frequent][:15]
    for s, c in top:
        print(f"  {safe(s)!r}: {c}")
    pd.DataFrame([(s, c) for s, c in counts.most_common() if s in frequent],
                 columns=["suffix", "count"]).to_csv(
        RESULTS / "phase4_stripped_suffixes.csv", index=False)

    # ---- run all conditions ----
    rows, seen_rows = [], []
    for seed in SEEDS:
        for split_type in ["random", "grouped"]:
            splits = {}
            for ds in DATASETS:
                sub = df[df["dataset"] == ds].reset_index(drop=True)
                splits[ds] = (split(sub, seed) if split_type == "random"
                              else grouped_split(sub, seed))
                train, _, test = splits[ds]
                known = ~test["domain"].isin(UNKNOWN_PUBLISHER)
                seen = known & test["domain"].isin(set(train["domain"]))
                seen_rows.append({"dataset": ds, "split": split_type,
                                  "identifiable_share": known.mean(),
                                  "seen_in_train_share": seen.mean()})

            if split_type == "random":
                run_title_model(rows, seed, "random_orig_title", splits, df, "title")
                run_title_model(rows, seed, "random_clean_title", splits, df, "title_clean")
                run_domain_model(rows, seed, "random_split", splits, df)
            else:
                run_title_model(rows, seed, "grouped_clean_title", splits, df, "title_clean")
                run_domain_model(rows, seed, "grouped_split", splits, df)
        print(f"seed {seed} done")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "phase4_results.csv", index=False)

    # ---- website overlap ----
    seen = pd.DataFrame(seen_rows).groupby(["dataset", "split"]).mean().round(3)
    print("\n=== Share of test headlines from a website seen in training ===")
    print("(identifiable_share = test rows whose website is identifiable)")
    print(seen.to_string())

    # ---- results per test ----
    print(f"\n=== Mean +/- std over {len(SEEDS)} splits ===")
    for test_name, _, _ in TESTS:
        print(f"\n{test_name}")
        sub = res[res["test"] == test_name]
        out = []
        for (cond, model), g in sub.groupby(["condition", "model"], sort=False):
            out.append({"condition": cond, "model": model,
                        "macro_f1": fmt(g, "macro_f1"),
                        "roc_auc": fmt(g, "roc_auc"),
                        "fake_prec": fmt(g, "fake_precision"),
                        "fake_rec": fmt(g, "fake_recall")})
        print(pd.DataFrame(out).to_string(index=False))

    # ---- gaps ----
    lr = (res[res["model"] == "tfidf_lr"]
          .groupby(["condition", "test"])[["macro_f1", "roc_auc"]].mean())
    print("\n=== LR gap: same-source minus cross-source ===")
    for cond in lr.index.get_level_values(0).unique():
        for m in ["macro_f1", "roc_auc"]:
            a = lr.loc[(cond, "PF -> PF"), m] - lr.loc[(cond, "PF -> GC"), m]
            b = lr.loc[(cond, "GC -> GC"), m] - lr.loc[(cond, "GC -> PF"), m]
            print(f"{cond:20s} {m:9s} PF->PF minus PF->GC = {a:.3f}   "
                  f"GC->GC minus GC->PF = {b:.3f}")

    # ---- top words (descriptive only; fitted on all of each dataset) ----
    print("\n=== Words and phrases the model leans on (descriptive, not scored) ===")
    words = []
    for ds in DATASETS:
        sub = df[df["dataset"] == ds]
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        X = vec.fit_transform(sub["title_clean"])
        clf = LogisticRegression(C=1, class_weight="balanced", max_iter=1000)
        clf.fit(X, sub["label"])
        names = np.array(vec.get_feature_names_out())
        order = np.argsort(clf.coef_[0])
        top_real, top_fake = names[order[:15]], names[order[::-1][:15]]
        print(f"\n{ds} -> toward FAKE: {safe(', '.join(top_fake))}")
        print(f"{ds} -> toward REAL: {safe(', '.join(top_real))}")
        for w in top_fake:
            words.append({"dataset": ds, "toward": "fake", "term": w})
        for w in top_real:
            words.append({"dataset": ds, "toward": "real", "term": w})
    pd.DataFrame(words).to_csv(RESULTS / "phase4_top_words.csv", index=False)

    print("\nSaved: results/phase4_results.csv, phase4_stripped_suffixes.csv, phase4_top_words.csv")


if __name__ == "__main__":
    main()
