"""Data cleaning for the AI Layoffs Register.

Turns the raw register (data/ai-layoffs-register.csv) into a model-ready table of
job cuts. Every step here matches a decision described in the project proposal.

Run directly to print a verification summary:
    python src/cleaning.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "ai-layoffs-register.csv"
SECTOR_MAP_PATH = ROOT / "data" / "sector_map.json"  # created by the AI-assisted step

TOP_N_COUNTRIES = 8

# Columns that directly encode the answer (or how it was recorded). They stay in the
# cleaned table for reference but must never be used as model features.
LEAKY_COLUMNS = [
    "Attribution",
    "What the employer said",
    "Why not counted",
    "Counts in US index",
    "Roles counted",
    "Roles reported (not counted)",
    "size_source",
]


# --------
# Loading
# --------
# Read the register exactly as published.
def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


# Separate job cuts from workforce statements.
# The dataset's documentation says workforce statements (e.g. "we will hire fewer
# people") are not layoff events, so they are only used as descriptive context.
def split_kinds(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cuts = raw[raw["Kind"] == "cut"].copy()
    statements = raw[raw["Kind"] == "workforce statement"].copy()
    return cuts.reset_index(drop=True), statements.reset_index(drop=True)


# --------------------------
# Individual cleaning steps
# --------------------------


# Create the label: employer_attributed = 1 if the employer itself named AI
# (explicit or mixed), 0 if only outside sources blamed AI.
def add_label(df: pd.DataFrame) -> pd.DataFrame:
    df["employer_attributed"] = (
        df["Attribution"].isin(["explicit", "mixed"]).astype(int)
    )
    return df


# Combine the two size columns into one, keeping track of where it came from.
# The register puts a figure in 'Roles counted' when it is confident the roles were
# cut because of AI, and in 'Roles reported (not counted)' otherwise; a row never has
# both. Rows with neither are kept and flagged rather than dropped, because dropping
# them would remove 49 real events and bias the sample toward well-documented cuts.
def add_layoff_size(df: pd.DataFrame) -> pd.DataFrame:
    counted = df["Roles counted"]
    reported = df["Roles reported (not counted)"]
    df["layoff_size"] = counted.fillna(reported)
    df["size_source"] = np.select(
        [counted.notna(), reported.notna()], ["counted", "reported"], default="missing"
    )
    df["size_missing"] = df["layoff_size"].isna().astype(int)
    # log1p keeps the order of sizes but stops a few huge cuts from dominating.
    df["log_size"] = np.log1p(df["layoff_size"])
    return df


_WORD_FRACTIONS = {
    r"\bhalf\b": 50.0,
    r"\bone[- ]third\b|\ba third\b": 100 / 3,
    r"\bone[- ]quarter\b|\ba quarter\b": 25.0,
    r"\bone[- ]fifth\b|\ba fifth\b": 20.0,
    r"\bone in six\b": 100 / 6,
}
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)


# Extract the first percentage mentioned in a free-text field.
# Examples: '~7% of ~34,100 employees' -> 7.0, 'about a third (press)' -> 33.3,
# 'Undisclosed (...)' -> NaN. The first figure is used because the register writes
# the headline company-wide share first and adds sub-unit shares after it.
def parse_percent(text) -> float:
    if not isinstance(text, str):
        return np.nan
    m = _PERCENT_RE.search(text)
    if m:
        return float(m.group(1))
    lower = text.lower()
    for pattern, value in _WORD_FRACTIONS.items():
        if re.search(pattern, lower):
            return round(value, 1)
    return np.nan


# Parse the free-text '% of workforce' column into a number (pct_workforce).
def add_workforce_pct(df: pd.DataFrame) -> pd.DataFrame:
    df["pct_workforce"] = df["% of workforce"].map(parse_percent)
    return df


# Convert the Date text to a real date and derive year and quarter from it.
def add_dates(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
    df["year"] = df["date"].dt.year
    df["quarter"] = df["date"].dt.to_period("Q").astype(str)  # e.g. '2026Q2'
    return df


# Return the names of the job-family indicator columns (those starting with 'jf_').
def job_family_columns(df: pd.DataFrame) -> list[str]:
    return sorted(c for c in df.columns if c.startswith("jf_"))


# Turn a job-family name into a column name, e.g. 'Product and design' -> 'jf_product_and_design'.
def _slug(name: str) -> str:
    return "jf_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# One-hot encode the multi-valued 'Job families' column ('; '-separated).
# 'Not specified' gets its own indicator so the model can tell 'no family named'
# apart from 'a family other than this one'.
def add_job_families(df: pd.DataFrame) -> pd.DataFrame:
    families = df["Job families"].fillna("Not specified").str.split(r";\s*")
    all_families = sorted({f for fams in families for f in fams})
    for fam in all_families:
        df[_slug(fam)] = families.map(lambda fams, fam=fam: int(fam in fams))
    df["n_job_families"] = families.map(
        lambda fams: 0 if fams == ["Not specified"] else len(fams)
    )
    return df


# Keep the top-N countries by number of cuts; group the long tail as 'Other'.
# 53 countries is too many categories for 320 rows: most would appear once or twice,
# which gives the models nothing to learn from.
def add_country_group(df: pd.DataFrame, top_n: int = TOP_N_COUNTRIES) -> pd.DataFrame:
    top = df["Country"].value_counts().nlargest(top_n).index
    df["country_group"] = df["Country"].where(df["Country"].isin(top), "Other")
    return df


# Map free-text sector labels to broad groups.
# The mapping is produced by the AI-assisted step (LangChain + Gemini) and reviewed
# by hand; it is saved to data/sector_map.json. Until that file exists every sector
# is marked 'Unmapped'.
def add_sector_group(df: pd.DataFrame, path: Path = SECTOR_MAP_PATH) -> pd.DataFrame:
    if path.exists():
        mapping = json.loads(path.read_text(encoding="utf-8"))
        df["sector_group"] = df["Sector"].map(mapping).fillna("Unmapped")
    else:
        df["sector_group"] = "Unmapped"
    return df


# Flag layoff-size outliers with the 1.5 x IQR rule.
# Outliers are flagged, not removed: a 25,000-role cut is a real event, not an error.
# Analyses use log_size so these points do not dominate.
def add_outlier_flags(df: pd.DataFrame) -> pd.DataFrame:
    q1, q3 = df["layoff_size"].quantile([0.25, 0.75])
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    df["size_outlier"] = (df["layoff_size"] > upper).astype(int)
    df.attrs["iqr_bounds"] = {"q1": q1, "q3": q3, "iqr": iqr, "upper": upper}
    return df


# --------
# Pipeline
# --------
# Run the full cleaning pipeline.
# Returns (cuts, statements): `cuts` is the 320-row analysis table; `statements`
# holds the workforce statements for descriptive context only.
def clean(raw: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    if raw is None:
        raw = load_raw()
    cuts, statements = split_kinds(raw)
    for step in (
        add_label,
        add_layoff_size,
        add_workforce_pct,
        add_dates,
        add_job_families,
        add_country_group,
        add_sector_group,
        add_outlier_flags,
    ):
        cuts = step(cuts)
    return cuts, statements


# Count and share of missing values per column (for the missing-value chart).
def missing_summary(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    cols = columns or list(df.columns)
    n_missing = df[cols].isna().sum()
    return (
        pd.DataFrame(
            {"missing": n_missing, "pct_missing": (n_missing / len(df) * 100).round(1)}
        )
        .query("missing > 0")
        .sort_values("missing", ascending=False)
    )


if __name__ == "__main__":
    raw = load_raw()
    cuts, statements = clean(raw)

    print(f"Raw register: {raw.shape[0]} rows x {raw.shape[1]} columns")
    print(f"Cuts: {len(cuts)}   Workforce statements: {len(statements)}\n")

    print("Label (employer_attributed):")
    print(
        cuts["employer_attributed"]
        .value_counts()
        .rename({1: "1 = employer", 0: "0 = blamed"})
        .to_string(),
        "\n",
    )

    print("Layoff size source:")
    print(cuts["size_source"].value_counts().to_string())
    print(cuts["layoff_size"].describe().round(1).to_string(), "\n")

    b = cuts.attrs["iqr_bounds"]
    print(
        f"IQR outliers: {cuts['size_outlier'].sum()} cuts above {b['upper']:.0f} roles "
        f"(Q1={b['q1']:.0f}, Q3={b['q3']:.0f})\n"
    )

    pct = cuts["pct_workforce"]
    print(
        f"% of workforce: {cuts['% of workforce'].notna().sum()} non-empty text values -> "
        f"{pct.notna().sum()} parsed numbers (median {pct.median():.1f}%)\n"
    )

    print("Cuts per year:")
    print(cuts["year"].value_counts().sort_index().to_string(), "\n")

    print("Country groups:")
    print(cuts["country_group"].value_counts().to_string(), "\n")

    print("Job family indicators:")
    print(
        cuts[job_family_columns(cuts)].sum().sort_values(ascending=False).to_string(),
        "\n",
    )

    print(
        f"Sector labels: {cuts['Sector'].nunique()} distinct -> groups: "
        f"{cuts['sector_group'].unique().tolist()}\n"
    )

    print("Missing values (cleaned cuts table):")
    print(
        missing_summary(
            cuts, ["layoff_size", "pct_workforce", "% of workforce"]
        ).to_string()
    )
