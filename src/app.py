"""Streamlit report: AI Layoff Claims Analysis.

One long scrolling page (so browser print-to-PDF captures every section) covering the
full workflow: dataset, cleaning, EDA, hypothesis tests, machine learning, AI-assisted
analysis through LangChain + Gemini, and conclusions.

Run from the repository root:
    python -m streamlit run src/app.py
"""

from __future__ import annotations

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats as sps

import eda
import llm
import models
import stats
from cleaning import LEAKY_COLUMNS, clean, missing_summary

st.set_page_config(page_title="AI Layoff Claims Analysis", page_icon="📉", layout="wide")

# Print styles for the PDF export: hide the sidebar and toolbar, let the page grow past
# one screen, and keep charts and tables from splitting across pages.
st.markdown(
    """
    <style>
    @media print {
        [data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stToolbar"],
        [data-testid="stDecoration"], [data-testid="stStatusWidget"],
        [data-testid="stSidebarCollapsedControl"] { display: none !important; }
        html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"],
        [data-testid="stMain"], [data-testid="stMainBlockContainer"] {
            overflow: visible !important; height: auto !important;
            position: static !important;
        }
        [data-testid="stMainBlockContainer"] { padding: 0 1rem !important; max-width: 100% !important; }
        /* Controls do nothing on paper; the collapsed table preview is empty when printed. */
        [data-testid="stSelectbox"], [data-testid="stRadio"], [data-testid="stTextInput"],
        [data-testid="stButton"], [data-testid="stExpander"]:has(details:not([open])) {
            display: none !important;
        }
        [data-testid="stImage"], [data-testid="stTable"], [data-testid="stAlert"],
        [data-testid="stMetric"], figure, img, table { break-inside: avoid; }
        /* Keep headings with what follows, and captions with their chart. */
        [data-testid="stElementContainer"]:has(h2, h3, h4) { break-after: avoid; }
        [data-testid="stElementContainer"]:has([data-testid="stCaptionContainer"]) { break-before: avoid; }
        /* Even chart sizes: tall charts no longer fill a whole page. */
        [data-testid="stImage"] img { max-height: 7.6in; width: auto !important;
                                      max-width: 100%; object-fit: contain; }
        [data-testid="stVerticalBlock"] { gap: 0.6rem !important; }
        /* Bold one-line labels ("Observed counts", "Gemini's response") stay with what follows. */
        [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > p:only-child > strong:only-child) {
            break-after: avoid;
        }
        /* The long AI section starts on a fresh page; other sections flow on. */
        h2#ai-assisted-analysis { break-before: page; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LABEL = "employer_attributed"
DATASET_URL = "https://www.kaggle.com/datasets/ailayoffs/ai-layoffs-register-2023-2026-every-row-sourced"
REPO_URL = "https://github.com/CRoan3/CSC-405-Final-Project-AI-Layoff-Claims-Analysis"


# -----------------------------------------------
# Cached computations (run once, then reused)
# -----------------------------------------------
# cache_resource keeps the objects as they are (including DataFrame.attrs), so the
# cleaning, tests and 5-fold cross-validation only run on the first page load.

# Cleaned cuts table and workforce statements.
@st.cache_resource(show_spinner="Cleaning the data...")
def get_data():
    return clean()


# Every hypothesis test result.
@st.cache_resource(show_spinner="Running hypothesis tests...")
def get_tests():
    cuts, _ = get_data()
    return stats.run_all_tests(cuts)


# Cross-validated results for both models on all three feature sets (about a minute).
@st.cache_resource(show_spinner="Training and cross-validating the models (about a minute on first load)...")
def get_model_results():
    cuts, _ = get_data()
    return models.evaluate_all(cuts)


# Logistic regression coefficients for one feature set.
@st.cache_resource(show_spinner="Fitting logistic regression...")
def get_coefficients(feature_set: str):
    cuts, _ = get_data()
    return models.logistic_coefficients(cuts, feature_set)


# Random forest permutation importance on the Structured feature set.
@st.cache_resource(show_spinner="Measuring random forest feature importance...")
def get_importance():
    cuts, _ = get_data()
    return models.rf_permutation_importance(cuts, "Structured")


# Render a matplotlib figure to PNG bytes and close it. Sessions share the cached
# PNG, never a live Figure, so two viewers drawing at once cannot corrupt a chart.
def png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# Build a chart once and reuse it (charts are cached by name as PNG bytes).
@st.cache_resource(show_spinner=False)
def chart(name: str) -> bytes:
    cuts, _ = get_data()
    builders = {
        "missing": lambda: eda.missing_values_chart(cuts),
        "quarter": lambda: eda.cuts_per_quarter_chart(cuts),
        "year": lambda: eda.attribution_by_chart(
            cuts, "year", "Who attributed the cut to AI, by year",
            "The employer's share stays near three-quarters every year"),
        "tier": lambda: eda.attribution_by_chart(
            cuts, "Evidence tier", "Who attributed the cut to AI, by evidence tier",
            "Tier 1 = filings and company statements; Tier 3 = outside reporting only"),
        "sector": lambda: eda.attribution_by_chart(
            cuts, "sector_group", "Who attributed the cut to AI, by sector",
            "Sector groups from the AI-assisted mapping, reviewed and modified by hand", sort_by_size=True),
        "families": lambda: eda.job_family_heatmap(cuts),
        "size_dist": lambda: eda.size_distribution_chart(cuts),
        "size_attr": lambda: eda.size_by_attribution_chart(cuts),
        "size_pct": lambda: eda.size_vs_pct_chart(cuts),
    }
    return png(builders[name]())


# Show a chart (PNG bytes) followed by a caption that interprets it.
def figure(image: bytes, caption: str) -> None:
    st.image(image, width="stretch")
    st.caption(caption)


# Static table with decimals rounded to one place (prints in full, unlike st.dataframe).
def static_table(df: pd.DataFrame):
    return df.style.format(precision=1)


# Format a p-value for display.
def fmt_p(p: float) -> str:
    return "< 0.0001" if p < 1e-4 else f"{p:.3f}"


cuts, statements = get_data()
tests = {t["name"]: t for t in get_tests()}
n_cuts = len(cuts)
n_emp = int(cuts[LABEL].sum())
n_blamed = n_cuts - n_emp

# -------
# Sidebar
# -------
with st.sidebar:
    st.markdown("### Contents")
    st.markdown(
        "\n".join(
            f"- [{title}](#{anchor})"
            for title, anchor in [
                ("1. Overview", "overview"),
                ("2. Data cleaning", "data-cleaning"),
                ("3. Exploratory analysis", "exploratory-analysis"),
                ("4. Hypothesis tests", "hypothesis-tests"),
                ("5. Machine learning", "machine-learning"),
                ("6. AI-assisted analysis", "ai-assisted-analysis"),
                ("7. Conclusions", "conclusions"),
            ]
        )
    )
    st.markdown("---")
    st.markdown(f"[Dataset on Kaggle]({DATASET_URL})  \n[GitHub repository]({REPO_URL})")
    st.markdown(
        f"**Live AI assistant:** {'available' if llm.has_api_key() else 'needs GOOGLE_API_KEY in .env'}  \n"
        f"**Model:** {llm.MODEL_NAME}"
    )

# -----------
# 1. Overview
# -----------
st.title("Who Says AI Took the Job?")
st.markdown("#### Employer-attributed vs. outsider-blamed AI layoffs, 2023–2026")
st.markdown("**CSC 405 Final Project — Christopher Roan**")

st.header("1. Overview", anchor="overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("AI-linked job cuts", f"{n_cuts}")
c2.metric("Employer named AI", f"{n_emp}", f"{n_emp / n_cuts:.0%} of cuts", delta_color="off")
c3.metric("Only blamed by outsiders", f"{n_blamed}", f"{n_blamed / n_cuts:.0%} of cuts", delta_color="off")
c4.metric("Period", f"{cuts['date'].min():%Y}–{cuts['date'].max():%Y}",
          f"{cuts['date'].min():%b %Y} to {cuts['date'].max():%b %Y}", delta_color="off")

st.markdown(
    f"""
**Research question.** What distinguishes layoffs that employers themselves attribute to AI from
layoffs that only outside sources blame on AI, and can a model tell them apart using the event's
sector, country, timing, size, affected job families and the language of the reported claim?

**Why it matters.** "AI layoffs" are a headline topic, but the claim behind each one varies. Some
companies cite AI to signal efficiency to investors ("AI washing"), while journalists sometimes blame
AI for cuts the company explains differently. Knowing which cuts employers tie to AI themselves, and
how those differ from the rest, shows who is driving the AI-layoff narrative.

**Dataset.** [AI Layoffs Register 2023–2026, Every Row Sourced]({DATASET_URL}) (AI Layoffs Index,
methodology v1.36). The October 26, 2026 snapshot is saved in the repository (`data/`) so the analysis
is reproducible. It has {len(cuts) + len(statements)} rows × 20 columns: {n_cuts} job cuts and
{len(statements)} workforce statements (e.g. "we will hire fewer people"), which are not layoff events
and are used only for context.

**Label.** `employer_attributed` = 1 when the register's *Attribution* is **explicit** (the employer
named AI as the cause) or **mixed** (the employer named AI among other reasons); 0 when it is
**blamed** (only outside sources linked the cut to AI).
"""
)
st.dataframe(
    cuts["Attribution"].value_counts().rename_axis("Attribution").reset_index(name="cuts")
    .assign(label=lambda d: d["Attribution"].map({"explicit": 1, "mixed": 1, "blamed": 0})),
    hide_index=True,
)

# -----------------
# 2. Data cleaning
# -----------------
st.header("2. Data cleaning", anchor="data-cleaning")
b = cuts.attrs["iqr_bounds"]
st.markdown(
    f"""
All cleaning is done in `src/cleaning.py`. Every decision below is applied in code, so the cleaned
table can be rebuilt from the raw CSV.

**Data decisions**
1. **Rows:** kept the {n_cuts} rows where *Kind* = cut. The {len(statements)} workforce statements are
   not layoffs, as the dataset's documentation recommends.
2. **Layoff size:** the register stores a size in either *Roles counted* or *Roles reported (not
   counted)*, never both. They were combined into `layoff_size` with a flag for its source. The
   {int(cuts['size_missing'].sum())} cuts with neither were **kept and flagged** (`size_missing`), not
   dropped (see AI decision 2).
3. **% of workforce:** free text (e.g. "~7% of ~34,100 employees", "about a third (press)") parsed into a
   number by taking the first percentage mentioned, including word fractions. {int(cuts['pct_workforce'].notna().sum())}
   of {int(cuts['% of workforce'].notna().sum())} non-empty values parsed; the other
   {int(cuts['% of workforce'].notna().sum() - cuts['pct_workforce'].notna().sum())} contain no percentage
   (e.g. "Undisclosed", "low single digits").
4. **Sector:** {cuts['Sector'].nunique()} distinct free-text labels grouped into
   {cuts['sector_group'].nunique()} groups with Gemini, then reviewed and modified by hand (AI decision 1).
5. **Country:** the top 8 countries kept; the other {cuts.loc[cuts['country_group'] == 'Other', 'Country'].nunique()}
   grouped as "Other", because most appear only once or twice.
6. **Job families:** the "; "-separated list split into 12 indicator columns, plus a count of families named.
7. **Dates:** year and quarter derived from *Date*.
8. **Outliers:** {int(cuts['size_outlier'].sum())} cuts above {b['upper']:,.0f} roles flagged with the
   1.5 × IQR rule (Q1 = {b['q1']:.0f}, Q3 = {b['q3']:.0f}) and **kept**; analyses use log(1 + size)
   or rank-based tests instead (AI decision 3).
9. **Leakage control:** columns that encode the answer are never used as model features:
   {", ".join(f"`{c}`" for c in LEAKY_COLUMNS)}. `size_source` is included because whether a size was
   "counted" is part of how the register records attribution.
"""
)

st.subheader("Missing values")
figure(
    chart("missing"),
    "Figure 1. The two raw size columns are mostly empty on their own (69% and 47%), but each cut has at "
    "most one of them, so combining them leaves only 15% of cuts with no size. About a third of cuts give "
    "no share of workforce. Missing sizes are kept with a flag rather than dropped; AI decision 2 shows "
    "that missingness is not related to the label, tier, year, execution status or sector.",
)
st.dataframe(missing_summary(cuts, ["layoff_size", "pct_workforce", "% of workforce", "Roles counted",
                                    "Roles reported (not counted)"]), width="content")

with st.expander("Preview of the cleaned table", expanded=False):
    preview_cols = ["Company", "date", "sector_group", "country_group", "Evidence tier", "Execution",
                    "Attribution", LABEL, "layoff_size", "pct_workforce", "size_outlier", "Job families"]
    st.dataframe(cuts[preview_cols].head(25), hide_index=True)

# -------------------------
# 3. Exploratory analysis
# -------------------------
st.header("3. Exploratory analysis", anchor="exploratory-analysis")

st.subheader("Growth over time")
per_year = cuts["year"].value_counts().sort_index()
figure(
    chart("quarter"),
    f"Figure 2. AI-linked cuts grew from {per_year.get(2023, 0)} in 2023 to {per_year.get(2026, 0)} in 2026 "
    "(to October 26), peaking at 82 in 2026 Q2. The last quarter is partial, which is why it is drawn "
    "hollow; its drop should not be read as a decline.",
)

st.subheader("Who attributed the cut, by year and by evidence tier")
figure(
    chart("year"),
    "Figure 3. Despite the 17-fold growth in cuts, the employer's share stays around 70–80% every year. "
    "Test 2 confirms there is no significant change.",
)
figure(
    chart("tier"),
    "Figure 4. Tier 1 (filings and company statements) is 94% employer-attributed and Tier 2 is 66%. "
    "Tier 3 (outside reporting only) is 0% by the register's definition. Test 1 tests this.",
)
st.markdown("**Group-by: attribution share by year and tier**")
g1, g2 = st.columns(2)
g1.table(static_table(stats.attribution_share(cuts, "year")))
g2.table(static_table(stats.attribution_share(cuts, "Evidence tier")))

st.subheader("Sector")
figure(
    chart("sector"),
    "Figure 5. Banking and finance has the highest employer share (83%). Media and publishing (39% blamed), "
    "e-commerce and retail (37%) and telecom (35%) are blamed by outsiders most often. Groups with 10–16 cuts "
    "(EdTech, Healthcare, IT services, marketing, gaming) are too small for firm conclusions.",
)

st.subheader("Job families")
figure(
    chart("families"),
    "Figure 6. Customer service, operations and writing/translation have the highest share blamed only by "
    "outsiders (about 40%). These are the jobs people most expect AI to replace, which fits a pattern of "
    "reporters assuming AI is the cause for them. Content moderation and frontline work are 100% blamed, "
    "but rest on only 5 and 1 cuts.",
)

st.subheader("Layoff size and outliers")
figure(
    chart("size_dist"),
    f"Figure 7. Raw layoff size is extremely right-skewed (skewness {cuts['layoff_size'].skew():.1f}): most cuts "
    f"are a few hundred roles but a few reach {cuts['layoff_size'].max():,.0f}. On a log scale the distribution is "
    f"roughly symmetric (skewness {cuts['log_size'].skew():.2f}), which is why the analysis uses log size and "
    "rank-based tests rather than removing the large cuts.",
)
figure(
    chart("size_attr"),
    "Figure 8. The two groups have almost identical size distributions: similar medians, quartiles and "
    "spread. Who attributed the cut to AI does not depend on how big it was (Test 3).",
)
st.markdown("**Descriptive statistics: layoff size by attribution**")
st.table(static_table(stats.size_summary(cuts.assign(group=cuts[LABEL].map(eda.LABEL_NAMES)), "group")))
st.markdown("**Descriptive statistics: layoff size by year**")
st.table(static_table(stats.size_summary(cuts, "year")))
st.markdown("**Descriptive statistics: layoff size by sector**")
st.table(static_table(stats.size_summary(cuts, "sector_group").sort_values("cuts", ascending=False)))

figure(
    chart("size_pct"),
    "Figure 9. Bigger layoffs tend to cut a smaller share of the workforce (Test 5). This is a company-size "
    "effect: very large cuts come from very large companies, where even thousands of roles are a small share.",
)

# ---------------------
# 4. Hypothesis tests
# ---------------------
st.header("4. Hypothesis tests", anchor="hypothesis-tests")
st.markdown(
    "All tests use α = 0.05. For each test: the hypotheses, why the test fits, the statistic, the "
    "p-value, an effect size and the interpretation. Code: `src/stats.py`."
)

INTERPRETATIONS = {
    "Evidence tier × attribution": (
        "Evidence tier is strongly associated with who attributed the cut. Part of this is built into the data "
        "(Tier 3 is 'blamed' by definition), so the follow-up test drops Tier 3: the association between Tier 1 "
        "and Tier 2 is still significant and medium-sized. Cuts documented in filings and company statements are "
        "far more likely to be ones the employer itself tied to AI; that is a fact about where claims are "
        "published, and it matters for the models (Section 5)."
    ),
    "Year × attribution": (
        "There is no evidence that the employer's share changed over time. As AI-linked cuts grew from 12 to 201 "
        "per year, both employer-attributed and outsider-blamed cuts grew at the same rate: companies have not "
        "become more (or less) willing to name AI themselves. Every robustness check agrees."
    ),
    "Layoff size by attribution": (
        "There is no evidence that employer-attributed cuts are larger or smaller than outsider-blamed ones; the "
        "medians are close and the effect size is near zero. A Welch t-test on log size, run as a robustness "
        "check, agrees (table above)."
    ),
    "Layoff size over time": (
        "There is no significant trend in layoff size over time. AI-linked cuts are becoming more common, not "
        "bigger."
    ),
    "Log(size) vs % of workforce": (
        "Larger cuts (in roles) cut a smaller share of the workforce: a moderate negative correlation. This "
        "reflects company size, not severity: huge cuts happen at huge companies."
    ),
}

for i, t in enumerate(get_tests(), start=1):
    st.subheader(f"Test {i}: {t['name']}")
    st.markdown(
        f"**{t['test']}**  \n"
        f"**H₀:** {t['h0']}  \n**H₁:** {t['h1']}  \n"
        f"**Why this test:** {t['why']}"
    )
    st.markdown(
        "| Test statistic | p-value | Effect size | Decision (α = 0.05) |\n|---|---|---|---|\n"
        f"| **{t['statistic_name']} = {t['statistic']:.3f}**" + (f" (df = {t['dof']})" if "dof" in t else "")
        + f" | **{fmt_p(t['p_value'])}** | {t['effect_name']} = {t['effect_size']:.3f}"
        + (f" ({t['effect_strength']})" if "effect_strength" in t else "")
        + f" | **{t['decision']}** |"
    )
    if "table" in t:
        tc1, tc2 = st.columns(2)
        tc1.markdown("Observed counts")
        tc1.dataframe(t["table"])
        tc2.markdown(f"Expected counts under H₀ (minimum {t['min_expected']:.1f})")
        tc2.dataframe(t["expected"])
    if "original_table" in t:
        st.markdown("**Before merging: all four years**")
        oc1, oc2 = st.columns(2)
        oc1.markdown("Observed counts")
        oc1.dataframe(t["original_table"])
        oc2.markdown(f"Expected counts under H₀ (minimum {t['original_expected'].min().min():.1f})")
        oc2.dataframe(t["original_expected"])
    if "medians" in t:
        st.markdown(f"Medians: {', '.join(f'{k} {v:,.0f} roles (n={t['n'][k]})' for k, v in t['medians'].items())}")
    if "followup" in t:
        f = t["followup"]
        st.markdown(
            f"**Follow-up, {f['name']}:** χ² = {f['statistic']:.2f}, df = {f['dof']}, p = {fmt_p(f['p_value'])}, "
            f"Cramér's V = {f['effect_size']:.2f} ({f['effect_strength']}) → {f['decision']}."
        )
    robustness = list(t.get("robustness", []))
    if t["name"] == "Layoff size by attribution":
        sized = cuts.dropna(subset=["log_size"])
        wt, wp = sps.ttest_ind(sized.loc[sized[LABEL] == 1, "log_size"], sized.loc[sized[LABEL] == 0, "log_size"],
                               equal_var=False)
        robustness.append({"name": "Welch t-test on log(size)", "statistic_name": "t", "statistic": float(wt),
                           "p_value": float(wp), "note": "suggested by Gemini (AI decision 3)"})
    if robustness:
        st.markdown("**Robustness checks**")
        st.dataframe(
            pd.DataFrame([{"check": r["name"], "statistic": f"{r['statistic_name']} = {r['statistic']:.3f}",
                           "p-value": fmt_p(r["p_value"]), "note": r["note"]} for r in robustness]),
            hide_index=True, width="stretch",
        )
    st.info(f"**Interpretation.** {INTERPRETATIONS.get(t['name'], '')}")

# ---------------------
# 5. Machine learning
# ---------------------
st.header("5. Machine learning", anchor="machine-learning")
results, oof = get_model_results()
st.markdown(
    f"""
**Task:** predict `employer_attributed` (1 = employer named AI, 0 = blamed by outsiders). Code: `src/models.py`.

- **Baseline model: logistic regression.** Simple and interpretable; its coefficients show which factors
  make employer attribution more likely.
- **Advanced model: random forest** (300 trees). Captures interactions and non-linear effects.
- **Evaluation:** stratified {models.N_FOLDS}-fold cross-validation (a single test split would leave only
  about 17 blamed cuts). Encoders, scalers, imputers and the TF-IDF vocabulary are fitted **inside each
  training fold** through a scikit-learn Pipeline, so no information leaks from the test fold.
- **Class imbalance:** {n_emp} vs {n_blamed}, handled with `class_weight="balanced"`. Metrics focus on
  ROC-AUC, balanced accuracy and the minority 'blamed' class, because a model that always predicts
  'employer' already scores {n_emp / n_cuts:.0%} accuracy.
- **Leakage experiment:** each model is run on three cumulative feature sets:
  1. **Structured:** sector, country, year, execution status, job families, size, % of workforce and missing flags.
  2. **+ Evidence tier:** Tier 3 is 'blamed' by definition, so this partly hands the model the answer.
  3. **+ Tier + Claim text:** TF-IDF words from the reported claim, which sometimes quotes the employer.
"""
)

metric_choice = st.selectbox(
    "Metric to chart", ["roc_auc", "balanced_accuracy", "f1_blamed", "f1_macro"],
    format_func=lambda k: models.METRIC_NAMES[k],
)
figure(
    png(models.results_chart(results, metric_choice)),
    "Figure 10. Cross-validated performance by model and feature set. Structured features alone beat the "
    "majority-class baseline clearly (ROC-AUC about 0.72 vs 0.50). Adding evidence tier gives the largest "
    "jump; adding claim text adds little on top. The two models perform about the same.",
)
st.markdown("**Results table** (mean ± standard deviation over 5 folds)")
st.dataframe(models.results_table(results), hide_index=True, width="stretch")

st.subheader("ROC curves and confusion matrices")
fs_choice = st.radio("Feature set", list(models.FEATURE_SETS), horizontal=True)
# Fixed width keeps the square ROC chart from filling a whole printed page.
st.image(png(models.roc_chart(oof, fs_choice)), width=560)
st.image(png(models.confusion_chart(oof, fs_choice)), width="stretch")
st.caption(
    "Figure 11. Out-of-fold ROC curves and confusion matrices (threshold 0.5) for the selected feature set. On "
    "Structured features, logistic regression catches more blamed cuts (higher recall) while the random forest "
    "is more accurate on employer-attributed cuts: a different trade-off, not a better model."
)

st.subheader("What the models learned")
coefs = get_coefficients("Structured")
imp = get_importance()
st.image(png(models.coefficient_chart(coefs)), width="stretch")
st.image(png(models.importance_chart(imp)), width="stretch")
st.caption(
    "Figure 12. Top: logistic regression coefficients (Structured). Each category is compared with the others "
    "in its group, so 'Execution: fully carried out' in orange means less likely to be employer-attributed than "
    "partly carried-out cuts (94%), not usually blamed. Categories with very few cuts (reversed n=1, unknown "
    "n=4) have unreliable coefficients. Bottom: random forest permutation importance, measured on held-out folds. "
    "The top feature, '% of workforce not reported', is a reporting artifact: employers usually state a "
    "percentage and the press often does not."
)

words = get_coefficients("+ Tier + Claim text")
words = words[words["source"] == "text"]
w1, w2 = st.columns(2)
w1.markdown("**Claim words most linked to employer-attributed**")
w1.write(", ".join(words.nlargest(15, "coefficient")["feature"]))
w2.markdown("**Claim words most linked to blamed by others**")
w2.write(", ".join(words.nsmallest(15, "coefficient")["feature"]))

st.info(
    "**Interpretation.** The type of cut (country, execution status, job families, size, sector) separates the two "
    "groups only moderately (ROC-AUC about 0.72). The big gains come from evidence tier and claim text, which "
    "describe **how and where the cut was reported**: words like 'press', 'source', 'familiar', 'TechCrunch' and "
    "'CNBC' point to outsider blame; 'CEO', 'release', 'email' and 'headcount' point to the employer. With the 25 "
    "Tier 3 cuts removed, tier still adds about 0.08 ROC-AUC (AI decision 5), so it carries real information "
    "about source type, but the 0.88–0.89 results should not be read as the ability to tell the kinds of layoffs "
    "apart. Sector, once added, barely changed performance."
)

# ---------------------------
# 6. AI-assisted analysis
# ---------------------------
st.header("6. AI-assisted analysis", anchor="ai-assisted-analysis")
st.markdown(
    f"""
Every major decision was put to **Gemini ({llm.MODEL_NAME}) through LangChain** (`src/llm.py`), using the
pattern `PromptTemplate | ChatGoogleGenerativeAI | output parser`. Python computed the facts (counts, tables,
test results) and sent a short text summary; **the LLM never read the raw table**, because LLMs handle
tabular data and arithmetic poorly. Each response was then checked, often with an extra test, and
**accepted, modified or rejected** with a reason.

The interactions are saved in `ai_log.json`, so this section is reproducible without an API key. Re-running
a prompt would not reproduce the exact same text, because LLM output is not deterministic even at
temperature 0.
"""
)
log = llm.load_log()
verdict_counts = pd.Series([e["decision"] for e in log]).value_counts()
v1, v2, v3 = st.columns(3)
v1.metric("Accepted", int(verdict_counts.get("accepted", 0)))
v2.metric("Modified", int(verdict_counts.get("modified", 0)))
v3.metric("Rejected", int(verdict_counts.get("rejected", 0)))

VERDICT_ICON = {"accepted": "✅", "modified": "✏️", "rejected": "❌", "pending": "⏳"}
for i, e in enumerate(log, start=1):
    with st.expander(f"AI decision {i}: {e['title']} — {VERDICT_ICON.get(e['decision'], '')} {e['decision'].upper()}",
                     expanded=True):
        st.markdown(f"**Stage:** {e['step']} · **Model:** {e['model']} · **Run:** {e['timestamp'][:10]}")
        st.markdown("**Prompt sent to Gemini**")
        prompt_text = e["prompt"]
        if e["id"] == "sector_map":
            head, _, tail = prompt_text.partition("(count in brackets):")
            labels_part, _, rest = tail.partition("\n\nGroup these labels")
            n_lines = len([l for l in labels_part.splitlines() if l.strip()])
            prompt_text = (head + "(count in brackets):\n- " + "\n- ".join(
                l.strip("- ").strip() for l in labels_part.splitlines()[1:6])
                + f"\n... ({n_lines - 5} more labels; full prompt in ai_log.json)\n\nGroup these labels" + rest)
        st.text(prompt_text)
        st.markdown("**Gemini's response**")
        resp = e["response"]
        if isinstance(resp, dict):
            st.table(pd.DataFrame(resp["group_definitions"].items(), columns=["group", "definition"]).set_index("group"))
            st.markdown(f"*Gemini's notes:* {resp.get('notes', '')}")
            st.markdown(f"*Mapping:* {len(resp['mapping'])} labels mapped "
                        f"(full draft in `data/sector_map_ai_draft.json`).")
        else:
            st.markdown(resp)
        st.markdown(f"**Verdict: {e['decision'].upper()}**")
        if e["decision"] == "accepted":
            st.success(f"**Justification.** {e['justification']}")
        else:
            st.warning(f"**Justification.** {e['justification']}")
        if e.get("modifications"):
            mods = pd.DataFrame(e["modifications"])
            st.markdown(f"**Changes made to the mapping** ({len(mods)} labels moved)")
            st.table(mods.groupby(["from", "to", "reason"]).size().rename("labels").reset_index().set_index("from"))
        if e.get("code_change"):
            st.markdown(f"**Code changed as a result:** {e['code_change']}")

st.subheader("Ask the assistant about these results")
st.markdown(
    "This sends your question and a text summary of the results above to Gemini through LangChain. It needs a "
    "`GOOGLE_API_KEY` in `.env`. Like every AI answer in this report, treat it as a suggestion to check, not a fact."
)


# Text summary of the results that grounds the live assistant's answers.
@st.cache_resource(show_spinner=False)
def results_summary() -> str:
    lines = [f"{n_cuts} cuts: {n_emp} employer-attributed, {n_blamed} blamed by others."]
    for t in get_tests():
        lines.append(f"Test '{t['name']}' ({t['test']}): {t['statistic_name']} = {t['statistic']:.3f}, "
                     f"p = {t['p_value']:.4g}, {t['effect_name']} = {t['effect_size']:.3f}, {t['decision']}.")
    lines.append("Model results (5-fold CV):\n" + models.results_table(results).to_string(index=False))
    lines.append("Top logistic regression coefficients (Structured): " + "; ".join(
        f"{l} {c:+.2f}" for l, c in zip(coefs["label"].head(10), coefs["coefficient"].head(10))))
    lines.append("Attribution share by year:\n" + stats.attribution_share(cuts, "year").to_string())
    lines.append("Attribution share by sector:\n" + stats.attribution_share(cuts, "sector_group").to_string())
    return "\n".join(lines)


if "qa" not in st.session_state:
    st.session_state.qa = []
question = st.text_input("Your question", placeholder="e.g. Why does adding evidence tier improve the models so much?")
if st.button("Ask Gemini", disabled=not llm.has_api_key()) and question.strip():
    with st.spinner("Asking Gemini..."):
        st.session_state.qa.append((question, llm.ask_assistant(question, results_summary())))
if not llm.has_api_key():
    st.caption("The live assistant is disabled because no API key was found. Everything else works without one.")
for q, a in reversed(st.session_state.qa):
    st.markdown(f"**Q:** {q}")
    st.markdown(a)

# ---------------
# 7. Conclusions
# ---------------
st.header("7. Conclusions", anchor="conclusions")
st.markdown(
    """
**Findings**
1. **The narrative grew; the split didn't.** AI-linked cuts grew 17-fold from 2023 to 2026, but the share that
   employers attribute to AI themselves stayed at about three-quarters every year (Test 2).
2. **Who attributes a cut to AI is mostly about reporting, not about the cut.** Employer-attributed and blamed
   cuts are the same size (Test 3), and sector, country, timing and job families separate them only moderately
   (ROC-AUC about 0.72). The strongest signals are where the claim was published (evidence tier) and how it was
   worded (claim text): reporting language marks outsider blame.
3. **Outsiders blame AI most for the jobs people expect AI to replace:** customer service, operations and writing
   (about 40% blamed), and in media, retail and telecom. Banking cuts are the most often owned by the employer.
4. **Bigger cuts are a smaller share of the workforce** (Test 5), a company-size effect.

**Limitations**
- **Selection bias:** the register only contains layoffs someone publicly linked to AI. The results describe how
  AI-linked layoffs differ from each other, not whether AI causes layoffs in general.
- **Small sample:** 320 cuts and only 85 blamed. Cross-validation helps, but estimates have wide uncertainty
  (fold-to-fold standard deviations of 0.02–0.08) and small groups (n < 20) should not be over-interpreted.
- **Multiple testing:** five tests at α = 0.05 give about a 23% chance of at least one false positive. Both
  significant results (p < 0.0001 and p ≈ 3 × 10⁻⁷) survive a Bonferroni correction (α = 0.01) easily.
- **Leakage:** evidence tier, claim text and even '% of workforce not reported' partly encode how the attribution
  was recorded. The Structured model is the honest estimate.
- **Data quality:** the register is compiled by its maintainers' AI operator and updated weekly; this analysis
  uses one fixed snapshot.

**On using AI for data science**
Gemini was useful: it confirmed the missing-value and outlier strategies, and it corrected an over-strict rule
of thumb for the chi-square test. But every response needed checking. It placed social media with newspapers,
which hid a real difference (29% vs 61% employer-attributed); it claimed a skewness of 0.26 meant normality
(a Shapiro–Wilk test disagreed); and it called evidence tier pure leakage (removing Tier 3 showed otherwise).
The pattern: the AI was reliable on the **mechanics** of analysis when Python did the computing, and unreliable on
the **meaning** of the data, which still needed someone who understood it.
"""
)
st.caption(f"Source code and data: {REPO_URL}")
