"""Descriptive statistics and hypothesis tests for the AI Layoffs Register.

Every test returns a dictionary with the null and alternative hypotheses, why the test
fits, the test statistic, the p-value, an effect size and the decision at alpha = 0.05,
so the Streamlit report can show all of it without recomputing anything.

Run directly to print every result: python src/stats.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from cleaning import clean

ALPHA = 0.05
LABEL = "employer_attributed"
LABEL_NAMES = {1: "Employer-attributed", 0: "Blamed by others"}


# ----------------------
# Descriptive statistics
# ----------------------
# Mean, median, quartiles, IQR and standard deviation of layoff size for each group.
# Only cuts with a known size are included; n_missing shows how many were left out.
def size_summary(df: pd.DataFrame, by: str) -> pd.DataFrame:
    grouped = df.groupby(by)["layoff_size"]
    out = pd.DataFrame(
        {
            "cuts": df.groupby(by).size(),
            "n_with_size": grouped.count(),
            "n_missing": grouped.apply(lambda s: s.isna().sum()),
            "mean": grouped.mean(),
            "median": grouped.median(),
            "q1": grouped.quantile(0.25),
            "q3": grouped.quantile(0.75),
            "std": grouped.std(),
        }
    )
    out["iqr"] = out["q3"] - out["q1"]
    return out.round(1)


# Count and share of employer-attributed vs blamed cuts within each group.
def attribution_share(df: pd.DataFrame, by: str) -> pd.DataFrame:
    counts = pd.crosstab(df[by], df[LABEL]).rename(columns=LABEL_NAMES)
    counts["total"] = counts.sum(axis=1)
    counts["pct_employer"] = (counts[LABEL_NAMES[1]] / counts["total"] * 100).round(1)
    return counts


# ----------------
# Helper functions
# ----------------
# Turn a p-value into the reject / fail-to-reject decision at ALPHA.
def _decision(p: float) -> str:
    return "Reject H0" if p < ALPHA else "Fail to reject H0"


# Cramér's V: strength of association for a chi-square table (0 = none, 1 = perfect).
def cramers_v(chi2: float, table: pd.DataFrame) -> float:
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * k)))


# Rule-of-thumb label for Cramér's V with k = 1 (Cohen: 0.1 small, 0.3 medium, 0.5 large).
def _strength(v: float) -> str:
    if v < 0.1:
        return "negligible"
    if v < 0.3:
        return "small"
    if v < 0.5:
        return "medium"
    return "large"


# Run a chi-square test of independence and package the result.
# Also reports the smallest expected count, because the test is only reliable when
# every expected count is at least 5.
def _chi_square(
    df: pd.DataFrame, row: str, name: str, h0: str, h1: str, why: str
) -> dict:
    table = pd.crosstab(df[row], df[LABEL]).rename(columns=LABEL_NAMES)
    chi2, p, dof, expected = stats.chi2_contingency(table)
    v = cramers_v(chi2, table)
    return {
        "name": name,
        "test": "Chi-square test of independence",
        "h0": h0,
        "h1": h1,
        "why": why,
        "table": table,
        "expected": pd.DataFrame(
            expected, index=table.index, columns=table.columns
        ).round(1),
        "min_expected": float(expected.min()),
        "statistic": float(chi2),
        "statistic_name": "chi2",
        "dof": int(dof),
        "p_value": float(p),
        "effect_size": v,
        "effect_name": "Cramér's V",
        "effect_strength": _strength(v),
        "decision": _decision(p),
    }


# ----------------
# Hypothesis tests
# ----------------
# Test 1: is the evidence tier related to who attributed the cut to AI?
# Tier 3 (outside reporting only) can never be employer-attributed by the register's
# definition, which inflates the association. A follow-up test on Tier 1 vs Tier 2
# only checks whether a real association remains once that built-in case is removed.
def test_tier_vs_attribution(df: pd.DataFrame) -> dict:
    result = _chi_square(
        df,
        "Evidence tier",
        name="Evidence tier × attribution",
        h0="Evidence tier and employer attribution are independent.",
        h1="Evidence tier and employer attribution are associated.",
        why=(
            "Both variables are categorical, so a chi-square test checks whether their "
            "counts are related. Using the binary label (employer vs blamed) instead of "
            "the three attribution levels keeps every expected count large enough."
        ),
    )
    result["followup"] = _chi_square(
        df[df["Evidence tier"].isin(["Tier 1", "Tier 2"])],
        "Evidence tier",
        name="Tier 1 vs Tier 2 only",
        h0="Among Tier 1 and Tier 2 cuts, evidence tier and employer attribution are independent.",
        h1="Among Tier 1 and Tier 2 cuts, evidence tier and employer attribution are associated.",
        why=(
            "Tier 3 cuts are 'blamed' by definition, so they are removed to test whether "
            "the association is more than a consequence of how the register defines tiers."
        ),
    )
    return result


# Test 2: has the share of cuts that employers attribute to AI changed by year?
# 2023 has only 12 cuts, which gives an expected 'blamed' count of 3.2. Chi-square
# needs every expected count to be at least 5, so 2023 is merged with 2024.
def test_year_vs_attribution(df: pd.DataFrame) -> dict:
    grouped = df.assign(
        year_group=df["year"].map(lambda y: "2023–24" if y <= 2024 else str(y))
    )
    return _chi_square(
        grouped,
        "year_group",
        name="Year × attribution",
        h0="The share of cuts that employers attribute to AI is the same every year.",
        h1="The share of employer-attributed cuts differs between years.",
        why=(
            "Year is treated as a category and the label is binary, so a chi-square test "
            "compares the proportions across years. 2023 (12 cuts) is merged with 2024 "
            "because on its own its expected 'blamed' count is 3.2, below the minimum of 5 "
            "the test needs to be reliable."
        ),
    )


# Test 3: are employer-attributed cuts larger or smaller than blamed cuts?
# Rank-biserial correlation is the effect size: the probability that a random
# employer-attributed cut is larger than a random blamed cut, rescaled to -1..1.
def test_size_by_attribution(df: pd.DataFrame) -> dict:
    sized = df.dropna(subset=["layoff_size"])
    emp = sized.loc[sized[LABEL] == 1, "layoff_size"]
    blamed = sized.loc[sized[LABEL] == 0, "layoff_size"]
    u, p = stats.mannwhitneyu(emp, blamed, alternative="two-sided")
    r = 2 * u / (len(emp) * len(blamed)) - 1
    return {
        "name": "Layoff size by attribution",
        "test": "Mann–Whitney U test",
        "h0": "Layoff size has the same distribution for employer-attributed and blamed cuts.",
        "h1": "Layoff size differs between employer-attributed and blamed cuts.",
        "why": (
            "Layoff sizes are heavily right-skewed (median 290, maximum 25,000), so a "
            "t-test's normality assumption fails. Mann–Whitney compares ranks, so a few "
            "very large cuts cannot dominate the result."
        ),
        "n": {LABEL_NAMES[1]: len(emp), LABEL_NAMES[0]: len(blamed)},
        "medians": {
            LABEL_NAMES[1]: float(emp.median()),
            LABEL_NAMES[0]: float(blamed.median()),
        },
        "statistic": float(u),
        "statistic_name": "U",
        "p_value": float(p),
        "effect_size": float(r),
        "effect_name": "Rank-biserial r",
        "decision": _decision(p),
    }


# Test 4: are AI-linked cuts getting larger over time?
def test_size_over_time(df: pd.DataFrame) -> dict:
    sized = df.dropna(subset=["log_size"])
    rho, p = stats.spearmanr(
        sized["date"].map(pd.Timestamp.toordinal), sized["log_size"]
    )
    return {
        "name": "Layoff size over time",
        "test": "Spearman rank correlation",
        "h0": "There is no monotonic relationship between event date and layoff size (ρ = 0).",
        "h1": "Layoff size tends to rise or fall over time (ρ ≠ 0).",
        "why": (
            "Spearman correlation measures whether one variable tends to increase as the "
            "other does without assuming a straight-line trend or normal data. Because it "
            "uses ranks, log(size) and size give the same result."
        ),
        "n": len(sized),
        "statistic": float(rho),
        "statistic_name": "ρ",
        "p_value": float(p),
        "effect_size": float(rho),
        "effect_name": "Spearman ρ",
        "decision": _decision(p),
    }


# Test 5: do bigger cuts (in roles) also cut a bigger share of the workforce?
def test_size_vs_pct(df: pd.DataFrame) -> dict:
    both = df.dropna(subset=["log_size", "pct_workforce"])
    r, p = stats.pearsonr(both["log_size"], both["pct_workforce"])
    return {
        "name": "Log(size) vs % of workforce",
        "test": "Pearson correlation",
        "h0": "log(layoff size) and % of workforce cut are not linearly correlated (r = 0).",
        "h1": "log(layoff size) and % of workforce cut are linearly correlated (r ≠ 0).",
        "why": (
            "Both are numeric. Pearson measures the strength of a linear relationship; "
            "using log(size) reduces the skew that would otherwise let a few huge cuts "
            "drive r. Only cuts with both values are used."
        ),
        "n": len(both),
        "statistic": float(r),
        "statistic_name": "r",
        "p_value": float(p),
        "effect_size": float(r),
        "effect_name": "Pearson r",
        "decision": _decision(p),
    }


# Run every hypothesis test and return the results in report order.
def run_all_tests(df: pd.DataFrame) -> list[dict]:
    return [
        test_tier_vs_attribution(df),
        test_year_vs_attribution(df),
        test_size_by_attribution(df),
        test_size_over_time(df),
        test_size_vs_pct(df),
    ]


if __name__ == "__main__":
    cuts, _ = clean()
    pd.set_option("display.width", 140)

    print("Layoff size by attribution:")
    print(
        size_summary(
            cuts.assign(label=cuts[LABEL].map(LABEL_NAMES)), "label"
        ).to_string(),
        "\n",
    )
    print("Layoff size by year:")
    print(size_summary(cuts, "year").to_string(), "\n")
    print("Attribution share by year:")
    print(attribution_share(cuts, "year").to_string(), "\n")
    print("Attribution share by evidence tier:")
    print(attribution_share(cuts, "Evidence tier").to_string(), "\n")

    for res in run_all_tests(cuts):
        print("=" * 70)
        print(f"{res['name']}  ({res['test']})")
        print(f"  H0: {res['h0']}")
        line = f"  {res['statistic_name']} = {res['statistic']:.3f}"
        if "dof" in res:
            line += (
                f", df = {res['dof']}, min expected count = {res['min_expected']:.1f}"
            )
        print(line + f", p = {res['p_value']:.4g}")
        strength = f" ({res['effect_strength']})" if "effect_strength" in res else ""
        print(f"  {res['effect_name']} = {res['effect_size']:.3f}{strength}")
        if "medians" in res:
            print(f"  medians: {res['medians']}  n: {res['n']}")
        elif "n" in res:
            print(f"  n = {res['n']}")
        print(f"  -> {res['decision']}")
        if "followup" in res:
            f = res["followup"]
            print(
                f"  Follow-up, {f['name']}: chi2 = {f['statistic']:.3f}, df = {f['dof']}, "
                f"min expected = {f['min_expected']:.1f}, p = {f['p_value']:.4g}, "
                f"V = {f['effect_size']:.3f} ({f['effect_strength']}) -> {f['decision']}"
            )
