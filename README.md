# Cross-Source Headline Classification: Do Fake-News Patterns Transfer from PolitiFact to GossipCop?

Question: if a classifier learns to predict real/fake labels from headlines on one source (PolitiFact, politics), does it still work on a different source (GossipCop, entertainment)?

**Live demo:** https://fake-news-cross-source-classifier.streamlit.app/

![Demo screenshot](results/demo_screenshot.png)

## Contents

Problem statement, objective, scope, dataset, tech stack, methods, models, evaluation, results, error analysis, demo, limitations, future work, project structure, how to reproduce.

## Problem statement

Fact-checking sites have already labeled thousands of stories real or fake, and many projects train a model on one such dataset and report a single high score. That score says little about whether the model learned what fake headlines look like in general, or only the habits of one source (its topics, names, writing style and publishers). If a model is going to help people decide what to check first, it matters whether it still works on headlines from somewhere else.

## Objective

1. Build a classifier that predicts whether a headline was labeled real or fake, using only the headline text.
2. Test it within the same source and across sources (train on PolitiFact and test on GossipCop, and the reverse).
3. Measure how much performance drops across sources, and check whether shortcuts such as website names or small training size explain it.
4. Compare every model with simple baselines, so it is clear whether anything was learned.

## Scope: what this is, and is not

- It predicts the real/fake **label a source site gave a headline**, from the headline wording only.
- It does **not** check whether a claim is true and never looks up evidence. It is a triage aid for deciding what a person should look at first.
- It is not an article-level detector. The FakeNewsNet CSVs contain headlines, not article text.
- It is not time-aware: the data has no reliable publication dates, so no time-based split was possible.

## Dataset

FakeNewsNet (https://github.com/KaiDMML/FakeNewsNet), PolitiFact and GossipCop subsets, commit `654361e1c8d5baa751baf1dac5032df621652280`. Only the headline (`title`) is used as model input. The website (`domain`, taken from the URL) is used only for the shortcut checks, never as a model input.

Cleaning (`src/data.py`) removed empty titles, headlines that appear with both labels inside one dataset, repeated headlines (compared after lowercasing and removing punctuation), and GossipCop headlines that also appear in PolitiFact.

| | Raw | After cleaning | Fake share after cleaning |
|---|---|---|---|
| PolitiFact (politics) | 1,056 | 981 | 43% |
| GossipCop (entertainment) | 22,140 | 20,608 | 23% |

## Tech stack

| Tool | Use |
|---|---|
| Python 3.12 | Main language |
| pandas, NumPy | Loading, cleaning and summarizing data |
| scikit-learn | TF-IDF, logistic regression, linear SVM, splits, metrics |
| tldextract | Extracting the website name for shortcut checks |
| matplotlib | Confusion matrices |
| PyTorch (CPU) and Hugging Face Transformers | DistilBERT fine-tuning |
| joblib | Saving the demo models |
| Streamlit and Streamlit Community Cloud | Demo app and hosting |
| Git and GitHub | Version control |

## Methods

- **Splits:** stratified 70/15/15 train/validation/test within each source, repeated over random splits (5 for the first baselines, 10 for the main table).
- **Tuning:** the validation split picks the regularization strength and the decision threshold (the threshold that maximizes macro-F1 on validation). For cross-source tests the target dataset is never used for any choice.
- **Tests:** PolitiFact to PolitiFact and GossipCop to GossipCop use the held-out test split. PolitiFact to GossipCop and GossipCop to PolitiFact use the whole other dataset.
- **Uncertainty:** 95% bootstrap intervals from resampling the test headlines 200 times per split, pooled over splits.
- **Shortcut checks:** a website-only baseline, removing publisher text from titles, and website-grouped splits where no website appears in both train and test.
- **Training-size check:** a GossipCop model trained on 686 headlines (PolitiFact's training size).

## Models

| Model | Details |
|---|---|
| Majority class | Always predicts "real" |
| Random | Guesses fake at the training fake rate |
| TF-IDF + logistic regression | 1 to 2 word n-grams, class weights balanced, C chosen from {0.1, 1, 10} on validation |
| TF-IDF + linear SVM | Same features, C chosen from {0.01, 0.1, 1}; scores passed through a sigmoid so the same threshold search applies |
| Website only | Fake rate per website from training data, smoothed; unseen websites get the overall rate |
| DistilBERT | `distilbert-base-uncased`, 3 epochs, learning rate 3e-5, batch 16, headlines capped at 48 tokens, class-weighted loss, no tuning; trained on CPU |

## Evaluation metrics

Macro-F1 (treats both classes equally), fake-class precision and recall, balanced accuracy, ROC-AUC (does not depend on the threshold or the fake share) and confusion matrices. Accuracy alone is not reported as a headline metric, because always guessing "real" gets about 57% on PolitiFact and 77% on GossipCop.

## Results

TF-IDF with logistic regression, mean over 10 random splits (`src/phase3_svm_ci.py`).

| Trained on, tested on | Macro-F1 [95% interval] | ROC-AUC [95% interval] | Fake precision | Fake recall | Majority-class macro-F1 |
|---|---|---|---|---|---|
| PolitiFact to PolitiFact | 0.80 [0.72, 0.87] | 0.89 [0.81, 0.94] | 0.78 | 0.77 | 0.36 |
| GossipCop to GossipCop | 0.78 [0.76, 0.80] | 0.87 [0.85, 0.89] | 0.67 | 0.65 | 0.44 |
| PolitiFact to GossipCop | 0.42 [0.38, 0.47] | 0.51 [0.49, 0.53] | 0.23 | 0.63 | 0.44 |
| GossipCop to PolitiFact | 0.50 [0.45, 0.54] | 0.60 [0.56, 0.64] | 0.62 | 0.18 | 0.36 |

- Within a source, the model is far above the baselines. Across sources it falls to roughly chance. The intervals for same-source and cross-source results do not overlap.
- A linear SVM gave the same picture (macro-F1 within 0.01 of logistic regression on every test).
- PolitiFact's test split has only about 148 headlines, so its interval is wide.

### Checks on possible explanations (`src/phase3_svm_ci.py`, `src/phase4_leakage.py`)

| Check | Result |
|---|---|
| Website name only (no headline), random split | Within about 0.02 (PolitiFact) and 0.04 (GossipCop) macro-F1 of the headline model |
| Website name only, website-grouped split | Macro-F1 0.57 (PolitiFact) and 0.49 (GossipCop) |
| Headline model, random vs website-grouped split, publisher text removed | Changed by less than 0.01 |
| Publisher text removed from titles | No measurable change (it affected 0.2% to 1.7% of titles) |
| GossipCop model trained on only 686 headlines, tested on GossipCop | Macro-F1 about 0.70, ROC-AUC about 0.78 to 0.80 |

Reading: shared websites do not explain the within-source scores, and small training size does not explain the drop across sources. The cause of the drop is **not established**. The words each model leans on suggest topic and name patterns (celebrity names in GossipCop, event and document words in PolitiFact), but this was not tested directly, for example by masking names.

### DistilBERT (`src/phase5_distilbert.py`)

Equal training size (686 headlines per source), 5 seeds (mean), compared with logistic regression on the same headlines.

| Trained on, tested on | DistilBERT macro-F1 | Logistic regression macro-F1 | DistilBERT ROC-AUC | Logistic regression ROC-AUC |
|---|---|---|---|---|
| PolitiFact to PolitiFact | 0.88 | 0.80 | 0.95 | 0.88 |
| GossipCop to GossipCop | 0.71 | 0.70 | 0.80 | 0.77 |
| PolitiFact to GossipCop (3,000-headline sample) | 0.37 | 0.43 | 0.55 | 0.52 |
| GossipCop to PolitiFact | 0.51 | 0.45 | 0.58 | 0.59 |

DistilBERT improved results within a source but not across sources. Training sets are small, DistilBERT was not tuned, and these runs have no confidence intervals. The GossipCop numbers here are lower than in the main table because they use 686 training headlines, not the full training split.

## Error analysis (`src/phase6_errors.py`, one split, logistic regression)

- **Score quality:** within a source, a higher score meant more fake-labeled headlines (top fifth by score: 90% fake for PolitiFact, 71% for GossipCop). Across sources the score is almost flat (PolitiFact-trained model on GossipCop: 21% fake in the bottom fifth, 26% in the top).
- **Confident mistakes:** GossipCop false alarms were dominated by Brad Pitt and Angelina Jolie headlines. The word "report" pointed to fake in GossipCop but appeared in real government documents in PolitiFact. Some PolitiFact "titles" were page or site names, not headlines.
- **Tags:** `results/phase6_error_sample.csv` holds 179 sampled errors; 81 were tagged by headline text (name, political, short, neutral, tabloid, noise, other) with AI assistance and reviewed by me. Tags describe what errors look like and do not show why the model made them.
- **Label check:** I checked 3 suspicious errors against outside sources. Two looked like label problems (an Ellen DeGeneres story reported by AP, Time and others, and a genuine Fox News article), and one was correctly labeled for its time (a hoax-site page claiming George H.W. Bush had died, rated false months before he did). Three checks cannot give a noise rate.

## Demo (`app.py`)

A Streamlit app that scores a headline with a PolitiFact-trained and a GossipCop-trained logistic regression model. Each reading shows a model score (not a probability) on a scale with a "check by hand" band around the decision threshold, and the words that moved the score. The band width (0.15) is a design choice, not a tuned setting. On held-out data from a model's own source (one split), its "rated fake" zone was labeled fake 90% of the time for PolitiFact (29 headlines) and 79% for GossipCop; on the other source's headlines the zones did not separate the labels. The demo uses the logistic regression models, not DistilBERT. The app also reads the results table from `results/phase3_summary.csv`.

## Limitations

- Headline text only: no article text, no evidence, no dates.
- Labels reflect how each site rated its stories, and some are debatable. 356 GossipCop headlines carried both labels and were removed, so some noise probably remains.
- The two datasets differ in size, topic and fake share. ROC-AUC is reported next to macro-F1 so threshold and fake-share effects can be separated.
- Random splits can put the same website in train and test. The website-grouped check shows this does not drive the headline model's scores.
- DistilBERT was trained on small sets, not tuned, and has no confidence intervals.
- Error tags are subjective, made by one person with AI assistance, on a small sample.
- The cause of the cross-source drop is not established.

## Future work (not done)

- Mask celebrity and political names and re-score, to test the name explanation directly.
- Audit a larger sample of labels against the original fact-checks.
- Have a second person tag the errors and measure agreement.
- Train DistilBERT on more data with a GPU, with tuning and confidence intervals.

## Project structure

```
src/
  data.py                  load, clean, de-duplicate, save counts
  phase2_baselines.py      baselines and TF-IDF + logistic regression
  phase3_svm_ci.py         SVM, bootstrap intervals, training-size check
  phase4_leakage.py        website and publisher-text checks
  phase5_timing.py         speed test for DistilBERT on CPU
  phase5_distilbert.py     DistilBERT vs logistic regression
  phase6_errors.py         error analysis
  train_demo_models.py     trains the two demo models
app.py                     Streamlit demo
.streamlit/config.toml     demo theme
models/demo_models.joblib  trained demo models (under 1 MB)
requirements.txt           packages needed by the hosted demo
results/                   measured results, tagged error sample, screenshot
```

## Reproduce

Python 3.12. Packages: `pandas scikit-learn matplotlib tldextract joblib streamlit`; for DistilBERT also `torch transformers`.

```
git clone --depth 1 https://github.com/KaiDMML/FakeNewsNet data/raw/FakeNewsNet
python src/data.py                          # cleaning and counts
python src/phase2_baselines.py              # baselines and TF-IDF, 5 splits
python src/phase3_svm_ci.py                 # SVM, intervals, size check
python src/phase4_leakage.py                # website and publisher-text checks
python src/phase5_distilbert.py 0 1 2 3 4   # DistilBERT, about 15 minutes per seed on CPU
python src/phase6_errors.py                 # error analysis
python src/train_demo_models.py             # train the demo models
streamlit run app.py
```

The raw data is not committed; the trained demo model is, so the hosted demo can load it.

## Data credit

FakeNewsNet: Shu, Mahudeswaran, Wang, Lee and Liu. Labels come from PolitiFact and GossipCop.
