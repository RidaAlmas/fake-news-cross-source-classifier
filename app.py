"""Headline label triage demo.  Run:  streamlit run app.py"""
import html
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path("models/demo_models.joblib")
SUMMARY_PATH = Path("results/phase3_summary.csv")
REPO_URL = "https://github.com/RidaAlmas/fake-news-cross-source-classifier"

INFO = {
    "PF": ("PolitiFact-trained model", "politics"),
    "GC": ("GossipCop-trained model", "celebrity and entertainment"),
}
ZONES = {
    "real": "Looks like headlines rated real",
    "review": "Not sure: check by hand",
    "fake": "Looks like headlines rated fake",
}
EXAMPLES = [
    ("Political style", "Senate votes to extend government funding through March"),
    ("Celebrity style", "Pop star announces surprise engagement after secret trip to Paris"),
    ("Sensational style", "BREAKING: Shocking report reveals secret plan hidden from the public"),
]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&display=swap');
:root { --ink:#17212b; --real:#1d7a6b; --review:#c58b12; --fake:#b5432f; }
[data-testid="stMainBlockContainer"], .block-container { max-width: 860px; padding-top: 2.4rem; }
.app-title { font-family:'Source Serif 4', Georgia, serif; font-size:2.4rem; font-weight:700;
             line-height:1.12; margin:0 0 .4rem; }
.app-sub { font-size:1.05rem; opacity:.82; max-width:64ch; margin:0 0 1.1rem; line-height:1.5; }
.notice { border-left:4px solid var(--review); background:rgba(197,139,18,.12);
          padding:.65rem .95rem; border-radius:0 6px 6px 0; font-size:.93rem;
          margin:0 0 1.3rem; max-width:70ch; }
.mtitle { font-weight:650; font-size:1.05rem; }
.msub { font-size:.85rem; opacity:.7; margin-bottom:.55rem; }
.status { font-size:1.2rem; font-weight:650; margin:.1rem 0; }
.status-real { color:var(--real); } .status-review { color:var(--review); }
.status-fake { color:var(--fake); }
.scale { display:flex; position:relative; height:12px; margin:18px 0 6px; }
.seg { height:100%; opacity:.88; }
.seg-real { background:var(--real); border-radius:6px 0 0 6px; }
.seg-review { background:var(--review); }
.seg-fake { background:var(--fake); border-radius:0 6px 6px 0; }
.marker { position:absolute; top:-5px; width:4px; height:22px; margin-left:-2px;
          background:var(--ink); border-radius:2px; box-shadow:0 0 0 2px #ffffff; }
.scale-labels { display:flex; justify-content:space-between; font-size:.78rem; opacity:.72; }
.verdict { border:1.5px solid; border-radius:8px; padding:.85rem 1.05rem; margin:1.1rem 0 .3rem; }
.verdict-title { font-weight:650; font-size:1.1rem; margin-bottom:.15rem; }
.verdict-real { border-color:var(--real); background:rgba(29,122,107,.09); }
.verdict-review { border-color:var(--review); background:rgba(197,139,18,.11); }
.verdict-fake { border-color:var(--fake); background:rgba(181,67,47,.09); }
.quote { font-family:'Source Serif 4', Georgia, serif; font-size:1.15rem; margin:.4rem 0 .9rem;
         padding-left:.8rem; border-left:3px solid rgba(128,128,128,.45); }
</style>
"""


@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_summary():
    """Measured results from Phase 3 (read from the saved file, not typed in)."""
    try:
        if not SUMMARY_PATH.exists():
            return None
        d = pd.read_csv(SUMMARY_PATH)
        order = ["PF -> PF", "GC -> GC", "PF -> GC", "GC -> PF"]
        names = {"PF -> PF": "PolitiFact to PolitiFact (same source)",
                 "GC -> GC": "GossipCop to GossipCop (same source)",
                 "PF -> GC": "PolitiFact to GossipCop (other source)",
                 "GC -> PF": "GossipCop to PolitiFact (other source)"}
        lr = d[d["model"] == "tfidf_lr"].set_index("test").loc[order]
        base = d[d["model"] == "majority"].set_index("test").loc[order]

        def interval(t, m):
            r = lr.loc[t]
            return f"{r[m + '_mean']:.2f} [{r[m + '_lo']:.2f}, {r[m + '_hi']:.2f}]"

        table = pd.DataFrame({
            "Trained on, tested on": [names[t] for t in order],
            "Macro-F1 [95% interval]": [interval(t, "macro_f1") for t in order],
            "ROC-AUC [95% interval]": [interval(t, "roc_auc") for t in order],
            "Majority-class macro-F1": [f"{base.loc[t, 'macro_f1_mean']:.2f}" for t in order],
        }).set_index("Trained on, tested on")
        chart = pd.DataFrame({
            "Trained on, tested on": ["PF to PF", "GC to GC", "PF to GC", "GC to PF"],
            "ROC-AUC (0.50 is chance)": [float(lr.loc[t, "roc_auc_mean"]) for t in order],
        })
        return table, chart
    except Exception:
        return None


def zone_key(score, thr, margin):
    if score >= thr + margin:
        return "fake"
    if score <= thr - margin:
        return "real"
    return "review"


def top_terms(pipe, text, k=5):
    vec = pipe.named_steps["tfidfvectorizer"]
    clf = pipe.named_steps["logisticregression"]
    X = vec.transform([text])
    names = vec.get_feature_names_out()
    idx = X.nonzero()[1]
    contrib = X.toarray()[0][idx] * clf.coef_[0][idx]
    order = np.argsort(contrib)
    toward_real = [(names[idx[i]], contrib[i]) for i in order[:k] if contrib[i] < 0]
    toward_fake = [(names[idx[i]], contrib[i]) for i in order[::-1][:k] if contrib[i] > 0]
    return toward_fake, toward_real


def scale_html(score, thr, margin):
    lo, hi = max(thr - margin, 0.0), min(thr + margin, 1.0)
    pos = min(max(score, 0.0), 1.0) * 100
    return (
        '<div class="scale">'
        f'<div class="seg seg-real" style="width:{lo * 100:.1f}%"></div>'
        f'<div class="seg seg-review" style="width:{(hi - lo) * 100:.1f}%"></div>'
        f'<div class="seg seg-fake" style="width:{(1 - hi) * 100:.1f}%"></div>'
        f'<div class="marker" style="left:{pos:.1f}%"></div>'
        '</div>'
        '<div class="scale-labels"><span>real-like wording</span>'
        '<span>fake-like wording</span></div>'
    )


def model_reading(code, headline, models):
    info = models[code]
    title, topic = INFO[code]
    score = float(info["model"].predict_proba([headline])[0, 1])
    key = zone_key(score, info["threshold"], info["margin"])
    with st.container(border=True):
        st.markdown(
            f'<div class="mtitle">{title}</div>'
            f'<div class="msub">Trained on {info["n_train"]:,} {topic} headlines</div>'
            f'<div class="status status-{key}">{ZONES[key]}</div>'
            + scale_html(score, info["threshold"], info["margin"]),
            unsafe_allow_html=True)
        st.caption(
            f"Model score {score:.2f}. This is not a probability. Teal, amber and red mark "
            f"where scores fall (amber is the review band around the {info['threshold']:.2f} "
            f"threshold); the dark line marks this headline.")
        st.caption(
            f"Built for {topic} headlines. On the other source's headlines, this model's "
            f"zones did not reliably separate fake-labeled from real-labeled headlines.")
        fake_t, real_t = top_terms(info["model"], headline)
        with st.expander("Words that moved the score"):
            st.write("Toward fake-labeled: " +
                     (", ".join(f"{w} ({c:+.2f})" for w, c in fake_t) or "none"))
            st.write("Toward real-labeled: " +
                     (", ".join(f"{w} ({c:+.2f})" for w, c in real_t) or "none"))
    return key


def triage(keys):
    if keys["PF"] == keys["GC"] and keys["PF"] != "review":
        if keys["PF"] == "real":
            return "real", ("Both models lean real-labeled",
                            "Low priority for review. This says nothing about whether "
                            "the story is true.")
        return "fake", ("Both models lean fake-labeled",
                        "Worth a closer look by a person. This says nothing about "
                        "whether the story is false.")
    return "review", ("Send to a person",
                      "The models disagree or are unsure, so wording alone isn't enough.")


def set_example(text):
    st.session_state["headline"] = text


# ------------------------------------------------------------------ page
st.set_page_config(page_title="Headline label triage", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="app-title">Headline label triage</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-sub">Reads a headline and shows which way its wording leans, using '
    'models trained on PolitiFact and GossipCop ratings. It helps a person decide what to '
    'check first.</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="notice"><b>This is a triage aid, not a fact-checker.</b> It predicts the '
    'label a fact-checking site tended to give headlines worded like this one. It does not '
    'check whether anything is true.</div>', unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Model file not found. Run: python src/train_demo_models.py")
    st.stop()

models = load_models()
tab_try, tab_results, tab_about = st.tabs(
    ["Try a headline", "Measured results", "About and limits"])

with tab_try:
    st.text_input("Headline", key="headline",
                  placeholder="Paste a headline and press Enter")
    st.caption("Examples I wrote (not from the dataset):")
    cols = st.columns(len(EXAMPLES))
    for col, (label, text) in zip(cols, EXAMPLES):
        col.button(label, on_click=set_example, args=(text,), use_container_width=True)

    headline = st.session_state.get("headline", "").strip()
    if not headline:
        st.info("Pick an example or paste a headline above.")
    elif headline.lower().startswith(("http://", "https://", "www.")):
        st.info("That looks like a web address. This demo reads headline text, not "
                "links. Paste the headline itself.")
    else:
        st.markdown(f'<div class="quote">{html.escape(headline)}</div>',
                    unsafe_allow_html=True)
        keys = {}
        left, right = st.columns(2)
        with left:
            keys["PF"] = model_reading("PF", headline, models)
        with right:
            keys["GC"] = model_reading("GC", headline, models)
        vkey, (vtitle, vtext) = triage(keys)
        st.markdown(
            f'<div class="verdict verdict-{vkey}"><div class="verdict-title">{vtitle}</div>'
            f'<div>{vtext}</div></div>', unsafe_allow_html=True)
        st.caption("This way of combining the two models is a design choice and was "
                   "not evaluated.")

with tab_results:
    st.subheader("Does a model trained on one source work on another?")
    st.write(
        "Same-source rows use headlines held out from training. Other-source rows test on "
        "the whole other dataset. A model that always guessed 'real' is the reference "
        "line for macro-F1; a ROC-AUC of 0.50 is chance.")
    summary = load_summary()
    if summary is None:
        st.info("Results file not found (results/phase3_summary.csv).")
    else:
        table, chart = summary
        st.table(table)
        st.bar_chart(chart, x="Trained on, tested on", y="ROC-AUC (0.50 is chance)",
                     sort=False, color="#1f4e79", height=300)
        st.caption("TF-IDF with logistic regression, mean over 10 random splits. Intervals "
                   "come from resampling the test headlines 200 times per split.")
    st.subheader("What the extra checks showed")
    st.markdown(
        "- **Website names.** A model that saw only the website scored within about 0.02 to "
        "0.04 macro-F1 of the headline model on random splits. When no website appeared in "
        "both training and test, it fell to 0.57 (PolitiFact) and 0.49 (GossipCop) while the "
        "headline model changed by less than 0.01.\n"
        "- **Training size.** A GossipCop model trained on only 686 headlines (PolitiFact's "
        "size) still reached about 0.70 macro-F1 within GossipCop, so small training size "
        "doesn't explain the drop across sources.\n"
        "- **A stronger model.** DistilBERT, trained on 686 headlines per source over 5 "
        "seeds, beat logistic regression within a source (macro-F1 0.88 vs 0.80 on PolitiFact, "
        "0.71 vs 0.70 on GossipCop). Across sources its ROC-AUC stayed at about 0.55 and 0.58.")
    st.caption("The cause of the drop across sources is not established. These checks "
               "rule out some explanations; they don't prove one.")

with tab_about:
    st.subheader("What this is")
    st.markdown(
        "- A classifier that predicts the real or fake label PolitiFact or GossipCop gave a "
        "headline, from the headline's wording only.\n"
        "- A test of whether that carries over to a different source.\n"
        "- Not a fact-checker. It never looks up evidence or compares a claim to sources.")
    st.subheader("Data")
    st.markdown(
        "FakeNewsNet, PolitiFact and GossipCop subsets. After removing duplicates and "
        "headlines with conflicting labels: 981 PolitiFact headlines (43% fake) and 20,608 "
        "GossipCop headlines (23% fake). Only the headline text is used as input.")
    st.subheader("Limits")
    st.markdown(
        "- Headline text only; no article text, no evidence, no publication dates.\n"
        "- Labels reflect how each site rated its stories, and some are debatable.\n"
        "- This demo uses the logistic regression models, not DistilBERT.\n"
        "- The 'check by hand' band is a design choice. On held-out data from a model's own "
        "source (one split), headlines in its 'rated fake' zone were labeled fake 90% of the "
        "time for PolitiFact (29 headlines) and 79% for GossipCop; in its 'rated real' zone, "
        "7.5% and 6%. On the other source's headlines the zones did not separate the labels.\n"
        "- Scores are not probabilities that a story is true or false.")
    st.markdown(f"Code and write-up: [{REPO_URL}]({REPO_URL})")
