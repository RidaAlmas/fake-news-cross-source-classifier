"""Phase 5: DistilBERT vs TF-IDF + logistic regression, on equal-sized training sets.

Run from the project root:  python src/phase5_distilbert.py 0
(0 is the seed. Later run:  python src/phase5_distilbert.py 1 2)
Finished seeds are saved to results/phase5_results.csv and skipped next time.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from phase2_baselines import DATA, best_threshold, score, split
from phase3_svm_ci import fit_best, predict_scores, subsample

RESULTS = Path("results")
OUT = RESULTS / "phase5_results.csv"
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 48
EPOCHS = 3
LR = 3e-5
TRAIN_BATCH = 16
INFER_BATCH = 64
GC_CROSS_N = 3000   # fixed random sample of GossipCop for the PF -> GC test
GC_VAL_N = 1000     # validation sample used to choose the threshold (GC models)
TESTS = ["PF -> PF", "GC -> GC", "PF -> GC", "GC -> PF"]
METRICS = ["macro_f1", "roc_auc", "fake_precision", "fake_recall", "balanced_acc"]


def log(msg, t0):
    print(f"[{(time.time() - t0) / 60:5.1f} min] {msg}", flush=True)


def train_distilbert(train, seed, t0):
    """Fine-tune DistilBERT on the given training headlines."""
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    labels = train["label"].values
    counts = np.bincount(labels, minlength=2)
    weights = torch.tensor(len(labels) / (2.0 * counts), dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)  # balanced, like the LR models

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    n = len(train)
    steps_per_epoch = int(np.ceil(n / TRAIN_BATCH))
    total = steps_per_epoch * EPOCHS
    warm = max(1, int(0.1 * total))
    sched = LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
                     else max(0.0, (total - s) / (total - warm)))

    texts = train["title"].tolist()
    rng = np.random.default_rng(seed)
    model.train()
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        running = 0.0
        for i in range(0, n, TRAIN_BATCH):
            idx = order[i:i + TRAIN_BATCH]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt")
            y = torch.tensor(labels[idx])
            loss = loss_fn(model(**enc).logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            running += loss.item()
        log(f"  epoch {epoch + 1}/{EPOCHS} done, average loss {running / steps_per_epoch:.3f}", t0)
    model.eval()
    return tok, model


def predict_probs(tok, model, texts):
    """Probability of 'fake'. Headlines are sorted by length to save time."""
    texts = list(texts)
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros(len(texts))
    with torch.no_grad():
        for i in range(0, len(texts), INFER_BATCH):
            idx = order[i:i + INFER_BATCH]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt")
            probs[idx] = torch.softmax(model(**enc).logits, dim=-1)[:, 1].numpy()
    return probs


def run_seed(df, seed, t0):
    pf = df[df["dataset"] == "politifact"]
    gc = df[df["dataset"] == "gossipcop"]
    pf_train, pf_val, pf_test = split(pf, seed)
    gc_train_full, gc_val_full, gc_test = split(gc, seed)

    n_train = len(pf_train)  # both sources use the same training size
    gc_train = subsample(gc_train_full, n_train, gc_train_full["label"].mean(), seed)
    gc_val = gc_val_full.sample(GC_VAL_N, random_state=seed)
    gc_cross = gc.sample(GC_CROSS_N, random_state=123)  # same sample for every seed

    setups = [
        ("PF", pf_train, pf_val, {"PF -> PF": pf_test, "PF -> GC": gc_cross}),
        ("GC", gc_train, gc_val, {"GC -> GC": gc_test, "GC -> PF": pf}),
    ]
    rng = np.random.default_rng(seed)
    rows = []
    for name, train, val, targets in setups:
        log(f"Training DistilBERT on {name}: {len(train)} headlines, "
            f"{train['label'].mean():.2f} fake", t0)
        tok, model = train_distilbert(train, seed, t0)
        thr_bert = best_threshold(val["label"].values,
                                  predict_probs(tok, model, val["title"]))
        lr_best = fit_best("tfidf_lr", train, val)  # LR on exactly the same headlines

        for test_name, test in targets.items():
            log(f"  predicting {test_name} ({len(test)} headlines)", t0)
            y = test["label"].values
            p_bert = predict_probs(tok, model, test["title"])
            p_lr = predict_scores(lr_best["model"], "tfidf_lr", test["title"])
            candidates = [
                ("distilbert", p_bert, thr_bert),
                ("tfidf_lr_same_data", p_lr, lr_best["thr"]),
                ("majority", np.zeros(len(y)), 0.5),
                ("random", rng.random(len(y)), 1 - train["label"].mean()),
            ]
            for model_name, prob, thr in candidates:
                rows.append({"seed": seed, "test": test_name, "model": model_name,
                             "n_train": len(train), "n_test": len(y),
                             "threshold": round(float(thr), 2),
                             **score(y, prob, thr)})
    return rows


def summarize(res):
    n_seeds = res["seed"].nunique()
    print(f"\n=== Mean +/- std over {n_seeds} seed(s) "
          f"(std is blank with only one seed) ===")
    for test_name in TESTS:
        sub = res[res["test"] == test_name]
        out = []
        for model_name in ["distilbert", "tfidf_lr_same_data", "majority", "random"]:
            g = sub[sub["model"] == model_name]
            row = {"model": model_name}
            for m in METRICS:
                std = g[m].std()
                row[m] = (f"{g[m].mean():.3f}" if np.isnan(std)
                          else f"{g[m].mean():.3f}+/-{std:.3f}")
            out.append(row)
        print(f"\n{test_name}  (train {int(sub['n_train'].iloc[0])}, "
              f"test {int(sub['n_test'].iloc[0])})")
        print(pd.DataFrame(out).to_string(index=False))


def main():
    seeds = [int(a) for a in sys.argv[1:]] or [0]
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    df["title"] = df["title"].astype(str)

    res = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    done = set(res["seed"].unique()) if len(res) else set()
    t0 = time.time()
    for seed in seeds:
        if seed in done:
            print(f"seed {seed} already finished, skipping")
            continue
        rows = run_seed(df, seed, t0)
        res = pd.concat([res, pd.DataFrame(rows)], ignore_index=True)
        res.to_csv(OUT, index=False)
        log(f"seed {seed} finished and saved", t0)
    summarize(res)
    print("\nSaved: results/phase5_results.csv")


if __name__ == "__main__":
    main()