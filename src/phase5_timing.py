"""Phase 5 timing test: how fast is DistilBERT on this computer?

Run from the project root:  python src/phase5_timing.py
Trains 10 small steps and predicts 320 headlines, then estimates full-run times.
"""
import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DATA = Path("data/processed/headlines_clean.csv")
MODEL = "distilbert-base-uncased"
MAX_LEN = 48
TRAIN_BATCH = 16
INFER_BATCH = 64
N_TRAIN = 160   # 10 steps of 16
N_INFER = 320

# Approximate sizes of the real data (from Phase 1 and the 70/15/15 split)
PF_TRAIN, PF_VAL, PF_TEST, PF_ALL = 686, 147, 148, 981
GC_TRAIN, GC_VAL, GC_TEST, GC_ALL = 14425, 3091, 3092, 20608
EPOCHS = 3


def minutes(seconds):
    return f"{seconds / 60:.1f} min"


def main():
    torch.manual_seed(0)
    print(f"CPU threads PyTorch will use: {torch.get_num_threads()}", flush=True)

    df = pd.read_csv(DATA)
    df["title"] = df["title"].astype(str)
    sample = df.sample(N_TRAIN + N_INFER, random_state=0)
    train, infer = sample.iloc[:N_TRAIN], sample.iloc[N_TRAIN:]

    print("Loading DistilBERT (first run downloads about 250 MB)...", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2)
    print(f"Loaded in {time.time() - t0:.0f} s", flush=True)

    # ---- training steps ----
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5)
    model.train()
    step_times = []
    for i in range(0, N_TRAIN, TRAIN_BATCH):
        chunk = train.iloc[i:i + TRAIN_BATCH]
        enc = tok(list(chunk["title"]), truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt")
        labels = torch.tensor(chunk["label"].values)
        t = time.time()
        out = model(**enc, labels=labels)
        out.loss.backward()
        opt.step()
        opt.zero_grad()
        step_times.append(time.time() - t)
        print(f"  train step {len(step_times)}: {step_times[-1]:.1f} s", flush=True)

    steady = step_times[1:]  # the first step is slower (warm-up)
    train_per_example = sum(steady) / len(steady) / TRAIN_BATCH

    # ---- prediction ----
    model.eval()
    t = time.time()
    with torch.no_grad():
        for i in range(0, N_INFER, INFER_BATCH):
            chunk = infer.iloc[i:i + INFER_BATCH]
            enc = tok(list(chunk["title"]), truncation=True, max_length=MAX_LEN,
                      padding=True, return_tensors="pt")
            model(**enc)
    infer_per_example = (time.time() - t) / N_INFER

    print("\n=== Measured speed on this computer ===")
    print(f"training:   {train_per_example * 1000:.0f} ms per headline")
    print(f"prediction: {infer_per_example * 1000:.0f} ms per headline")

    # ---- estimates ----
    pf_train = EPOCHS * PF_TRAIN * train_per_example
    gc_train = EPOCHS * GC_TRAIN * train_per_example
    pf_pred = (PF_VAL + PF_TEST + GC_ALL) * infer_per_example
    gc_pred = (GC_VAL + GC_TEST + PF_ALL) * infer_per_example

    print(f"\n=== Estimated time for ONE run ({EPOCHS} epochs) ===")
    print(f"Train on PolitiFact ({PF_TRAIN} headlines): training {minutes(pf_train)}, "
          f"predicting {minutes(pf_pred)}  -> total {minutes(pf_train + pf_pred)}")
    print(f"Train on GossipCop  ({GC_TRAIN} headlines): training {minutes(gc_train)}, "
          f"predicting {minutes(gc_pred)}  -> total {minutes(gc_train + gc_pred)}")
    both = pf_train + pf_pred + gc_train + gc_pred
    print(f"\nOne seed covering all four tests: about {minutes(both)}")
    print(f"Three seeds: about {minutes(3 * both)}")
    print("(Estimates only. Real runs add some overhead.)")


if __name__ == "__main__":
    main()