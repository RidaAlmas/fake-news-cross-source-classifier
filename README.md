# Cross-Source Headline Classification: Do Fake-News Patterns Transfer from PolitiFact to GossipCop?

Question: if a classifier learns to predict real/fake labels from headlines on one
source (PolitiFact, politics), does it still work on a different source (GossipCop, entertainment)?

Status: in progress. No results yet.

## What this is (and is not)
- It predicts the label a source site gave a headline, using headline wording only.
- It does not check whether a claim is true. It is a triage aid, not a fact-checker.

## Data
- FakeNewsNet (https://github.com/KaiDMML/FakeNewsNet), commit 654361e1c8d5baa751baf1dac5032df621652280
- Only the headline (title) is used as input.

## How to get the data
git clone --depth 1 https://github.com/KaiDMML/FakeNewsNet data/raw/FakeNewsNet

## Limitations (so far)
- Headline-only input.
- Labels reflect how each source site rated its stories.
- No time-aware split, because the data has no reliable dates.
