"""Phase 1: load, clean and de-duplicate FakeNewsNet headlines.

Run from the project root:  python src/data.py
"""
import re
from pathlib import Path

import pandas as pd
import tldextract

RAW_DIR = Path("data/raw/FakeNewsNet/dataset")
OUT_DIR = Path("data/processed")
RESULTS_DIR = Path("results")

# (dataset name, label, file name); label: fake = 1, real = 0
FILES = [
    ("politifact", 1, "politifact_fake.csv"),
    ("politifact", 0, "politifact_real.csv"),
    ("gossipcop", 1, "gossipcop_fake.csv"),
    ("gossipcop", 0, "gossipcop_real.csv"),
]

# Use the suffix list bundled with the package, so no internet is needed.
extract = tldextract.TLDExtract(suffix_list_urls=())


def normalize_title(title):
    """Lowercase, remove punctuation, collapse spaces."""
    t = str(title).lower()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def get_domain(url):
    """Website name from a URL, e.g. 'speedtalk.com'. Empty if missing."""
    if not isinstance(url, str) or not url.strip():
        return ""
    return extract(url).top_domain_under_public_suffix


def load_raw():
    frames = []
    for dataset, label, filename in FILES:
        df = pd.read_csv(
            RAW_DIR / filename,
            usecols=["id", "news_url", "title"],  # skip the huge tweet_ids column
            encoding="utf-8",
        )
        df["dataset"] = dataset
        df["label"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def clean(df):
    """Return the cleaned table and a log of row counts after each step."""
    log = []

    def record(step, frame):
        for ds in ["politifact", "gossipcop"]:
            sub = frame[frame["dataset"] == ds]
            fake = int(sub["label"].sum())
            real = len(sub) - fake
            log.append({
                "step": step,
                "dataset": ds,
                "rows": len(sub),
                "fake": fake,
                "real": real,
                "fake_share": round(fake / len(sub), 3) if len(sub) else None,
            })

    record("1_raw", df)

    # 2. Drop missing or empty headlines
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["title_norm"] = df["title"].apply(normalize_title)
    df = df[df["title_norm"] != ""].copy()
    record("2_drop_empty_titles", df)

    # 3. Drop headlines that appear in one dataset with BOTH labels
    conflict = df.groupby(["dataset", "title_norm"])["label"].transform("nunique") > 1
    df = df[~conflict].copy()
    record("3_drop_conflicting_labels", df)

    # 4. Drop repeated headlines inside each dataset (keep the first)
    df = df.drop_duplicates(subset=["dataset", "title_norm"], keep="first").copy()
    record("4_drop_duplicates_within_dataset", df)

    # 5. Drop GossipCop headlines that also appear in PolitiFact
    pf_titles = set(df.loc[df["dataset"] == "politifact", "title_norm"])
    overlap = (df["dataset"] == "gossipcop") & df["title_norm"].isin(pf_titles)
    df = df[~overlap].copy()
    record("5_drop_cross_dataset_overlap", df)

    # 6. Website name, kept ONLY for leakage checks (not a model input)
    df["domain"] = df["news_url"].apply(get_domain)

    return df.reset_index(drop=True), pd.DataFrame(log)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    df, log = clean(raw)

    log.to_csv(RESULTS_DIR / "data_summary.csv", index=False)
    cols = ["id", "dataset", "label", "title", "title_norm", "news_url", "domain"]
    df[cols].to_csv(OUT_DIR / "headlines_clean.csv", index=False)

    print("\n=== Row counts after each cleaning step ===")
    print(log.to_string(index=False))

    print("\n=== Websites (domains) ===")
    for ds in ["politifact", "gossipcop"]:
        sub = df[df["dataset"] == ds]
        print(f"{ds}: {sub['domain'].nunique()} unique domains, "
              f"{(sub['domain'] == '').sum()} rows with no domain")
        for label, name in [(1, "fake"), (0, "real")]:
            top = sub[sub["label"] == label]["domain"].value_counts().head(5)
            print(f"  top {name} domains: {top.to_dict()}")

    print("\n=== Sample of cleaned headlines (title only) ===")
    print(df.sample(6, random_state=0)[["dataset", "label", "title"]].to_string(index=False))

    print("\nSaved: results/data_summary.csv and data/processed/headlines_clean.csv")


if __name__ == "__main__":
    main()
