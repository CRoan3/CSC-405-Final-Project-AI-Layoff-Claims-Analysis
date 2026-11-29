"""AI-assisted analysis through LangChain and the Gemini API.

Every major data-preparation or analysis decision gets its own prompt. Python computes
the facts (counts, tables, test results) and sends Gemini a short text summary; the LLM
never reads the raw table. Each interaction is saved to ai_log.json with two fields for
the analyst to fill in: whether the advice was accepted, modified or rejected, and why.

The saved log makes the AI section reproducible: the app shows it without an API key,
and re-running a prompt is only needed to see a fresh answer (LLM output is not
deterministic, even at temperature 0).

Usage:
    python src/llm.py list                  # show every decision and its status
    python src/llm.py run sector_map        # run one decision and save it to the log
    python src/llm.py run sector_map --force   # re-run a decision that is already logged
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate

from cleaning import ROOT, clean

load_dotenv(ROOT / ".env")

# gemini-2.5-flash (used in the course demo) is no longer available to new API keys, so
# gemini-3.5-flash is used. Gemini models sometimes return 503 "high demand" errors, so
# if one is overloaded the next model in FALLBACK_MODELS is tried; the log records which
# model actually answered.
MODEL_NAME = "gemini-3.5-flash"
FALLBACK_MODELS = ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.8-flash"]
MAX_RETRIES = 0  # no retries on the same model: an overloaded model moves straight to the next one
TIMEOUT_SECONDS = 90  # give up on a single call after 90 seconds instead of waiting forever
ASSISTANT_TIMEOUT_SECONDS = 30  # the app's live question box waits less per model (someone is watching)
AI_LOG_PATH = ROOT / "ai_log.json"
SECTOR_DRAFT_PATH = ROOT / "data" / "sector_map_ai_draft.json"


# ----------------
# Gemini connection
# ----------------
# True when a real Gemini key is available (from .env locally or the environment).
def has_api_key() -> bool:
    key = os.getenv("GOOGLE_API_KEY", "")
    return bool(key) and key != "your-key-here"


# Create the Gemini chat model. Temperature 0 makes answers as repeatable as possible
# for the logged decisions; the live assistant uses a little more variety.
def get_llm(temperature: float = 0.0, model: str = MODEL_NAME, timeout: int = TIMEOUT_SECONDS):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model, temperature=temperature, max_retries=MAX_RETRIES, timeout=timeout
    )


# Run prompt | Gemini | parser, moving to the next model if one is out of quota (429),
# overloaded (503), times out (504) or is unavailable. Returns (response, name of the model that answered). Other errors, such as
# a bad API key, are raised straight away because another model would not fix them.
def invoke_with_fallback(prompt, parser, values: dict, temperature: float = 0.0, timeout: int = TIMEOUT_SECONDS):
    errors = []
    for model in [MODEL_NAME] + FALLBACK_MODELS:
        print(f"Asking {model}...", flush=True)
        try:
            chain = prompt | get_llm(temperature, model, timeout) | parser
            return chain.invoke(values), model
        except Exception as e:  # noqa: BLE001 - checked below
            msg = str(e)
            # 429 = this model's free-tier quota is used up; another model has its own quota.
            if any(s in msg for s in ("429", "RESOURCE_EXHAUSTED", "503", "504", "UNAVAILABLE",
                                      "DEADLINE_EXCEEDED", "NOT_FOUND", "timed out")):
                print(f"{model} unavailable ({msg[:60]}...), trying the next model")
                errors.append(f"{model}: {msg[:120]}")
                continue
            raise
    raise RuntimeError("Every Gemini model was unavailable. Try again later.\n" + "\n".join(errors))


# -------------
# The AI log
# -------------
# Read every saved AI interaction (an empty list if none have been run yet).
def load_log() -> list[dict]:
    if AI_LOG_PATH.exists():
        return json.loads(AI_LOG_PATH.read_text(encoding="utf-8"))
    return []


# Add or replace one entry in ai_log.json, keyed by its decision id. If the analyst has
# already written a verdict for that decision it is kept, but flagged for re-review
# because the response it judged has changed.
def save_entry(entry: dict) -> None:
    log = load_log()
    old = next((e for e in log if e["id"] == entry["id"]), None)
    if old and old.get("decision", "pending") != "pending":
        entry["decision"] = old["decision"]
        entry["justification"] = old["justification"]
        entry["needs_re_review"] = True
    log = [e for e in log if e["id"] != entry["id"]] + [entry]
    order = list(DECISIONS)
    log.sort(key=lambda e: order.index(e["id"]) if e["id"] in order else len(order))
    AI_LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------
# Context builders (Python computes)
# ---------------------------------
# Every distinct sector label among the cuts, with how many cuts use it.
def sector_context(cuts: pd.DataFrame) -> dict:
    counts = cuts["Sector"].value_counts()
    lines = "\n".join(f"- {label} ({n})" for label, n in counts.items())
    return {"n_labels": len(counts), "n_cuts": len(cuts), "labels": lines}


# How many cuts have no layoff size, and whether missing sizes differ by label.
def missing_size_context(cuts: pd.DataFrame) -> dict:
    by_missing = cuts.groupby("size_missing")["employer_attributed"].agg(["size", "mean"])
    return {
        "n_cuts": len(cuts),
        "n_missing": int(cuts["size_missing"].sum()),
        "pct_missing": f"{cuts['size_missing'].mean() * 100:.1f}",
        "employer_share_missing": f"{by_missing.loc[1, 'mean'] * 100:.1f}",
        "employer_share_present": f"{by_missing.loc[0, 'mean'] * 100:.1f}",
        "size_summary": cuts["layoff_size"].describe().round(1).to_string(),
    }


# Skew of layoff size and how many cuts the 1.5 x IQR rule flags.
def outlier_context(cuts: pd.DataFrame) -> dict:
    b = cuts.attrs["iqr_bounds"]
    sizes = cuts["layoff_size"].dropna()
    return {
        "n_sized": len(sizes),
        "q1": f"{b['q1']:.0f}",
        "q3": f"{b['q3']:.0f}",
        "upper": f"{b['upper']:.0f}",
        "n_outliers": int(cuts["size_outlier"].sum()),
        "median": f"{sizes.median():.0f}",
        "mean": f"{sizes.mean():.0f}",
        "max": f"{sizes.max():.0f}",
        "skew": f"{sizes.skew():.2f}",
        "log_skew": f"{(sizes.map(lambda v: __import__('math').log1p(v))).skew():.2f}",
    }


# The year x label table with its chi-square expected counts.
def chi_square_context(cuts: pd.DataFrame) -> dict:
    from scipy.stats import chi2_contingency

    table = pd.crosstab(cuts["year"], cuts["employer_attributed"]).rename(
        columns={0: "Blamed by others", 1: "Employer-attributed"}
    )
    _, _, _, expected = chi2_contingency(table)
    exp = pd.DataFrame(expected, index=table.index, columns=table.columns).round(1)
    return {"observed": table.to_string(), "expected": exp.to_string()}


# Cross-validated results, top features and top claim words from models.py.
def model_results_context(cuts: pd.DataFrame) -> dict:
    from models import evaluate_all, logistic_coefficients, results_table

    results, _ = evaluate_all(cuts)
    table = results_table(results)[["model", "features", "ROC-AUC", "Balanced accuracy", "F1 (blamed)"]]
    coefs = logistic_coefficients(cuts, "Structured")
    words = logistic_coefficients(cuts, "+ Tier + Claim text")
    words = words[words["source"] == "text"]
    return {
        "results": table.to_string(index=False),
        "top_features": "\n".join(f"- {l}: {c:+.2f}" for l, c in zip(coefs["label"].head(10), coefs["coefficient"].head(10))),
        "employer_words": ", ".join(words.nlargest(12, "coefficient")["feature"]),
        "blamed_words": ", ".join(words.nsmallest(12, "coefficient")["feature"]),
    }


# -----------------
# Decision prompts
# -----------------
# Shared opening for every decision prompt: who the assistant is and what the data is.
PROJECT_CONTEXT = (
    "You are assisting with a data science project on the AI Layoffs Register (2023-2026), "
    "which lists 320 job cuts that employers, filings or news reports linked to AI. The label "
    "is employer_attributed: 1 if the employer itself named AI as a cause (235 cuts), 0 if only "
    "outside sources blamed AI (85 cuts). The goal is to find what distinguishes the two groups."
)

DECISIONS = {
    "sector_map": {
        "title": "Grouping 231 free-text sector labels",
        "step": "Data cleaning",
        "parser": "json",
        "context": sector_context,
        "template": PROJECT_CONTEXT + """

The Sector column is free text with {n_labels} distinct labels across {n_cuts} cuts (count in brackets):
{labels}

Group these labels into about 10 broad sector groups suitable as a categorical feature in a
model trained on only 320 rows. Every group should have enough cuts to be useful. Keep the
group names short (e.g. "Software and big tech", "Banking and finance", "Telecom").

Return only JSON in exactly this form, with every label above mapped to one group:
{{
  "group_definitions": {{"<group name>": "<one sentence on what belongs in it>"}},
  "mapping": {{"<exact sector label>": "<group name>"}},
  "notes": "<labels you were unsure about and why>"
}}""",
    },
    "missing_size": {
        "title": "Handling cuts with no layoff size",
        "step": "Data cleaning",
        "parser": "str",
        "context": missing_size_context,
        "template": PROJECT_CONTEXT + """

Layoff size (number of roles) is missing for {n_missing} of {n_cuts} cuts ({pct_missing}%).
Among cuts with a missing size, {employer_share_missing}% are employer-attributed; among cuts
with a known size, {employer_share_present}% are.

Summary of the known sizes:
{size_summary}

How should I handle the missing sizes for (a) descriptive statistics and hypothesis tests and
(b) a logistic regression and random forest classifier? Consider dropping rows, median or
model-based imputation, and missing-value indicator flags. Recommend one approach for each
and explain the risks in under 200 words.""",
    },
    "outliers": {
        "title": "Handling layoff-size outliers",
        "step": "Exploratory analysis",
        "parser": "str",
        "context": outlier_context,
        "template": PROJECT_CONTEXT + """

Known layoff sizes ({n_sized} cuts): median {median}, mean {mean}, maximum {max},
skewness {skew}. The 1.5 x IQR rule (Q1 = {q1}, Q3 = {q3}) flags {n_outliers} cuts above
{upper} roles as outliers. After a log(1 + size) transform the skewness is {log_skew}.

The large cuts are real, documented events (for example a 25,000-role cut at a large company),
not data-entry errors. Should I remove, cap, transform or keep these outliers for EDA,
hypothesis tests (comparing size between the two groups) and the classifiers? Recommend an
approach and justify it in under 200 words.""",
    },
    "chi_square_years": {
        "title": "Low expected count in the year x attribution chi-square test",
        "step": "Hypothesis testing",
        "parser": "str",
        "context": chi_square_context,
        "template": PROJECT_CONTEXT + """

I want to test whether the share of employer-attributed cuts changed by year with a
chi-square test of independence. Observed counts:
{observed}

Expected counts under independence:
{expected}

Is the chi-square test valid here? If not, what should I do instead (for example merging
categories, Fisher's exact test, or something else), and what are the trade-offs? Answer in
under 200 words.""",
    },
    "model_interpretation": {
        "title": "Interpreting the model results and possible leakage",
        "step": "Machine learning",
        "parser": "str",
        "context": model_results_context,
        "template": PROJECT_CONTEXT + """

I trained a logistic regression and a random forest with stratified 5-fold cross-validation
on three cumulative feature sets: "Structured" (sector, country, year, execution status, job
families, layoff size, % of workforce and missing flags), "+ Evidence tier" (Tier 1 = filings
and company statements, Tier 3 = outside reporting only and always 'blamed' by definition),
and "+ Tier + Claim text" (TF-IDF of the reported claim). The majority-class baseline has
ROC-AUC 0.50 and accuracy 0.73.

Results (mean over 5 folds):
{results}

Largest logistic regression coefficients, Structured set (positive = employer-attributed):
{top_features}

Claim words most linked to employer-attributed: {employer_words}
Claim words most linked to blamed by others: {blamed_words}

Interpret these results. Which feature sets give an honest estimate of how well the two
groups can be told apart, and where might there be target leakage? What should I conclude
and what should I not claim? Answer in under 250 words.""",
    },
}


# -------------------
# Running a decision
# -------------------
# Fill the decision's prompt with facts computed from the data, send it through a
# LangChain chain (prompt | Gemini | parser), and save the interaction to the log.
def run_decision(decision_id: str, cuts: pd.DataFrame | None = None) -> dict:
    if not has_api_key():
        raise RuntimeError("No Gemini API key found. Add GOOGLE_API_KEY to .env (see .env.example).")
    spec = DECISIONS[decision_id]
    if cuts is None:
        cuts, _ = clean()
    values = spec["context"](cuts)

    prompt = PromptTemplate.from_template(spec["template"])
    parser = JsonOutputParser() if spec["parser"] == "json" else StrOutputParser()
    response, model_used = invoke_with_fallback(prompt, parser, values)

    entry = {
        "id": decision_id,
        "title": spec["title"],
        "step": spec["step"],
        "model": model_used,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt": prompt.format(**values),
        "response": response,
        "decision": "pending",  # analyst fills in: accepted / modified / rejected
        "justification": "",  # analyst fills in: why
    }
    if decision_id == "sector_map":
        _save_sector_draft(response, cuts)
    save_entry(entry)
    return entry


# Save Gemini's proposed sector mapping as a draft for review (it only becomes
# data/sector_map.json, and changes the analysis, after it has been checked by hand).
# Prints any sector labels the model forgot to map.
def _save_sector_draft(response: dict, cuts: pd.DataFrame) -> None:
    mapping = response.get("mapping", {})
    SECTOR_DRAFT_PATH.write_text(json.dumps(response, indent=2, ensure_ascii=False), encoding="utf-8")
    labels = set(cuts["Sector"].unique())
    unmapped = sorted(labels - set(mapping))
    extra = sorted(set(mapping) - labels)
    print(f"Draft saved to {SECTOR_DRAFT_PATH.relative_to(ROOT)}: {len(mapping)} labels mapped "
          f"into {len(set(mapping.values()))} groups.")
    if unmapped:
        print(f"WARNING: {len(unmapped)} labels were not mapped: {unmapped[:10]}")
    if extra:
        print(f"WARNING: {len(extra)} mapped labels do not exist in the data (altered text?): {extra[:10]}")


# ---------------
# Live assistant
# ---------------
# Answer a free-form question from the app, grounded in a text summary of the results.
# The model is told to say when the summary does not contain the answer instead of guessing.
def ask_assistant(question: str, results_summary: str) -> str:
    if not has_api_key():
        return "The live assistant needs a Gemini API key. Add GOOGLE_API_KEY to .env (see .env.example)."
    prompt = PromptTemplate.from_template(
        PROJECT_CONTEXT
        + """

Here is a summary of the analysis results, computed in Python:
{summary}

Answer the user's question using only these results and general statistical knowledge. If the
summary does not contain what is needed, say so rather than guessing numbers. Be concise.

Question: {question}"""
    )
    try:
        answer, _ = invoke_with_fallback(
            prompt, StrOutputParser(), {"summary": results_summary, "question": question},
            temperature=0.3, timeout=ASSISTANT_TIMEOUT_SECONDS,
        )
        return answer
    except Exception as e:  # noqa: BLE001 - the app must show a message, never crash
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            return ("The Gemini API key has used up its free-tier quota (about 20 requests per model per day). "
                    "Try again tomorrow, or use a key with a paid plan.")
        return f"Gemini could not answer right now ({msg[:150]}). Please try again in a minute."


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or args[0] == "list":
        logged = {e["id"]: e for e in load_log()}
        for did, spec in DECISIONS.items():
            status = logged[did]["decision"] if did in logged else "not run"
            print(f"{did:22} {status:10} {spec['title']}")
    elif args[0] == "run" and len(args) >= 2:
        did = args[1]
        if did not in DECISIONS:
            sys.exit(f"Unknown decision '{did}'. Choose from: {', '.join(DECISIONS)}")
        if did in {e["id"] for e in load_log()} and "--force" not in args:
            sys.exit(f"'{did}' is already in ai_log.json. Use --force to run it again.")
        entry = run_decision(did)
        print(f"\nPROMPT ({len(entry['prompt'])} characters) sent to {entry['model']}.\nRESPONSE:")
        resp = entry["response"]
        print(json.dumps({k: v for k, v in resp.items() if k != "mapping"}, indent=2, ensure_ascii=False)
              if isinstance(resp, dict) else resp)
    else:
        print(__doc__)
