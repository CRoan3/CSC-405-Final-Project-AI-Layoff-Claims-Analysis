"""Machine learning models for the AI Layoffs Register.

Question: can a model tell cuts that the employer itself attributed to AI (label 1)
apart from cuts that only outside sources blamed on AI (label 0)?

Two models (logistic regression baseline, random forest advanced) are each run on three
cumulative feature sets, so the report can show how much of the performance comes from
features that sit close to the label (evidence tier and the claim text):
    1. Structured           - sector, country, year, execution, job families, size, %
    2. + Evidence tier      - Tier 3 is 'blamed' by definition
    3. + Tier + Claim text  - TF-IDF words; claims sometimes quote the employer

All preprocessing lives inside a scikit-learn Pipeline, so encoders, scalers and the
TF-IDF vocabulary are fitted on the training folds only (no test-fold leakage).

Run directly to print every result and save the model charts to figures/: python src/models.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from cleaning import LEAKY_COLUMNS, clean, job_family_columns
from eda import (
    BLUE,
    FIGURES_DIR,
    LABEL,
    ORANGE,
    SEQUENTIAL,
    SURFACE,
    TEXT,
    TEXT_SECONDARY,
    _subtitle,
)

SEED = 405
N_FOLDS = 5
TEXT_COLUMN = "Claim"

FEATURE_SETS = {
    "Structured": {"tier": False, "text": False},
    "+ Evidence tier": {"tier": True, "text": False},
    "+ Tier + Claim text": {"tier": True, "text": True},
}

# Metrics for the minority class ('blamed', label 0) are reported because it is the hard
# class: a model that always says 'employer' already gets 73% accuracy and an F1 of 0.85
# for the employer class, while scoring 0 on every 'blamed' metric.
SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "roc_auc": "roc_auc",
    "f1_macro": "f1_macro",
    "precision_blamed": make_scorer(precision_score, pos_label=0, zero_division=0),
    "recall_blamed": make_scorer(recall_score, pos_label=0, zero_division=0),
    "f1_blamed": make_scorer(f1_score, pos_label=0, zero_division=0),
}
METRIC_NAMES = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "roc_auc": "ROC-AUC",
    "f1_macro": "Macro F1",
    "precision_blamed": "Precision (blamed)",
    "recall_blamed": "Recall (blamed)",
    "f1_blamed": "F1 (blamed)",
}


# -----------------
# Feature selection
# -----------------
# Categorical columns used as features. Sector group is only included once the
# AI-assisted mapping exists (otherwise every row is 'Unmapped' and it carries no signal).
def categorical_features(df: pd.DataFrame, include_tier: bool) -> list[str]:
    cols = ["country_group", "year", "Execution"]
    if df["sector_group"].nunique() > 1:
        cols.insert(0, "sector_group")
    if include_tier:
        cols.append("Evidence tier")
    return cols


# Numeric columns used as features: size, workforce share, their missing flags, the
# number of job families named and the 12 job-family indicators.
def numeric_features(df: pd.DataFrame) -> list[str]:
    return [
        "log_size",
        "size_missing",
        "pct_workforce",
        "pct_missing",
        "n_job_families",
    ] + job_family_columns(df)


# Add the one feature the cleaning step does not create (a missing flag for % of
# workforce), turn year into text so it is one-hot encoded, and check no leaky column
# slipped into the feature list.
def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    X = df.copy()
    X["pct_missing"] = X["pct_workforce"].isna().astype(int)
    X["year"] = X["year"].astype(str)
    used = set(categorical_features(X, True) + numeric_features(X) + [TEXT_COLUMN])
    assert not used & set(
        LEAKY_COLUMNS
    ), f"Leaky columns used as features: {used & set(LEAKY_COLUMNS)}"
    return X


# ---------------
# Model pipelines
# ---------------
# Preprocessing for one feature set. Missing sizes and percentages are filled with the
# training-fold median; the size_missing / pct_missing flags keep the fact that they
# were missing. Numeric columns are standardised so logistic regression coefficients are
# comparable (random forests are unaffected by scaling).
def build_preprocessor(
    df: pd.DataFrame, include_tier: bool, include_text: bool
) -> ColumnTransformer:
    transformers = [
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features(df, include_tier),
        ),
        (
            "num",
            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
            numeric_features(df),
        ),
    ]
    if include_text:
        transformers.append(
            (
                "text",
                TfidfVectorizer(
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=500,
                    sublinear_tf=True,
                ),
                TEXT_COLUMN,
            )
        )
    return ColumnTransformer(transformers)


# The two models. class_weight='balanced' makes mistakes on the smaller 'blamed' class
# count more, so neither model can do well by always predicting 'employer'.
def build_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(
            class_weight="balanced", max_iter=5000, C=1.0
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=-1,
        ),
    }


# Full pipeline (preprocessing + model) for one model and one feature set.
def build_pipeline(df: pd.DataFrame, model, feature_set: str) -> Pipeline:
    opts = FEATURE_SETS[feature_set]
    return Pipeline(
        [("prep", build_preprocessor(df, opts["tier"], opts["text"])), ("model", model)]
    )


# ----------
# Evaluation
# ----------
# The same 5 stratified folds are used for every model, so results are directly comparable.
def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)


# Cross-validate the majority-class baseline, both models on all three feature sets.
# Returns a table with the mean and standard deviation of every metric across folds,
# plus out-of-fold probabilities for the confusion matrices and ROC curves.
def evaluate_all(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    X, y = prepare_features(df), df[LABEL].to_numpy()
    rows, oof = [], {}

    runs = [("Majority-class baseline", "-", DummyClassifier(strategy="most_frequent"))]
    for fs in FEATURE_SETS:
        for name, model in build_models().items():
            runs.append((name, fs, build_pipeline(X, model, fs)))

    for name, fs, est in runs:
        scores = cross_validate(est, X, y, cv=cv_splitter(), scoring=SCORING)
        row = {"model": name, "features": fs}
        for key in SCORING:
            row[key] = scores[f"test_{key}"].mean()
            row[f"{key}_std"] = scores[f"test_{key}"].std()
        rows.append(row)
        if name != "Majority-class baseline":
            proba = cross_val_predict(
                est, X, y, cv=cv_splitter(), method="predict_proba"
            )[:, 1]
            oof[(name, fs)] = proba
    return pd.DataFrame(rows), {"y": y, "proba": oof}


# Compact results table for the report: mean ± std for the headline metrics.
def results_table(results: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "roc_auc",
        "balanced_accuracy",
        "f1_macro",
        "precision_blamed",
        "recall_blamed",
        "f1_blamed",
        "accuracy",
    ]
    out = results[["model", "features"]].copy()
    for k in keys:
        out[METRIC_NAMES[k]] = [
            f"{m:.3f} ± {s:.3f}" for m, s in zip(results[k], results[f"{k}_std"])
        ]
    return out


# ------------------
# Model explanations
# ------------------
# Plain-English names for the numeric features, used in charts and tables.
NUMERIC_LABELS = {
    "log_size": "Layoff size (log)",
    "size_missing": "Layoff size not reported",
    "pct_workforce": "% of workforce cut",
    "pct_missing": "% of workforce not reported",
    "n_job_families": "Number of job families named",
}

# What each Execution value means in the register.
EXECUTION_LABELS = {
    "announced": "announced, not yet carried out",
    "executed": "fully carried out",
    "partial": "partly carried out",
    "reversed": "reversed after announcement",
    "unknown": "status unknown",
}

# Prefixes the one-hot encoder adds to categorical features, and their readable names.
CATEGORY_PREFIXES = {
    "sector_group_": "Sector",
    "country_group_": "Country",
    "year_": "Year",
    "Execution_": "Execution",
    "Evidence tier_": "Evidence tier",
}


# Turn a model feature name into a readable label, e.g.
# 'Execution_executed' -> 'Execution: fully carried out',
# 'jf_content_moderation' -> 'Job family: Content moderation',
# 'ceo' (a claim-text word) -> 'Claim word: "ceo"'.
def readable_feature(name: str, source: str = "") -> str:
    if source == "text":
        return f'Claim word: "{name}"'
    if name == TEXT_COLUMN:
        return "Claim text (all words)"
    if name in NUMERIC_LABELS:
        return NUMERIC_LABELS[name]
    if name.startswith("jf_"):
        family = name.removeprefix("jf_").replace("_", " ").capitalize().replace(" it", " IT")
        return f"Job family: {family}"
    for prefix, label in CATEGORY_PREFIXES.items():
        if name.startswith(prefix):
            value = name.removeprefix(prefix)
            if label == "Execution":
                value = EXECUTION_LABELS.get(value, value)
            return f"{label}: {value}"
    # Whole columns (used by permutation importance), e.g. 'country_group' -> 'Country'.
    for prefix, label in CATEGORY_PREFIXES.items():
        if name == prefix.rstrip("_"):
            return label
    return name


# Fit logistic regression on all cuts and return its coefficients by feature.
# Positive = pushes toward 'employer-attributed'; negative = toward 'blamed by others'.
# Coefficients are used to explain the model, not to measure its accuracy.
def logistic_coefficients(df: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    X, y = prepare_features(df), df[LABEL]
    pipe = build_pipeline(X, build_models()["Logistic Regression"], feature_set).fit(
        X, y
    )
    names = pipe.named_steps["prep"].get_feature_names_out()
    coefs = pipe.named_steps["model"].coef_[0]
    out = pd.DataFrame({"feature": names, "coefficient": coefs})
    out["feature"] = out["feature"].str.replace(r"^(cat|num|text)__", "", regex=True)
    out["source"] = [n.split("__")[0] for n in names]
    out["label"] = [readable_feature(f, s) for f, s in zip(out["feature"], out["source"])]
    return out.sort_values("coefficient", key=np.abs, ascending=False).reset_index(
        drop=True
    )


# Permutation importance for the random forest, measured on held-out folds: shuffle one
# original column at a time and record how much ROC-AUC drops. Permuting the original
# column (not each one-hot dummy) gives one importance per real variable.
def rf_permutation_importance(
    df: pd.DataFrame, feature_set: str, n_repeats: int = 5
) -> pd.DataFrame:
    X, y = prepare_features(df), df[LABEL].to_numpy()
    opts = FEATURE_SETS[feature_set]
    cols = (
        categorical_features(X, opts["tier"])
        + numeric_features(X)
        + ([TEXT_COLUMN] if opts["text"] else [])
    )
    drops = []
    for train, test in cv_splitter().split(X, y):
        pipe = build_pipeline(X, build_models()["Random Forest"], feature_set).fit(
            X.iloc[train], y[train]
        )
        r = permutation_importance(
            pipe,
            X.iloc[test][cols],
            y[test],
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=SEED,
            n_jobs=-1,
        )
        drops.append(r.importances_mean)
    drops = np.array(drops)
    return (
        pd.DataFrame(
            {
                "feature": cols,
                "importance": drops.mean(axis=0),
                "std": drops.std(axis=0),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# -----------
# Model charts
# -----------
# Grouped bars: ROC-AUC (mean ± std over 5 folds) for each model and feature set, with
# the majority-class baseline (0.5) as a reference line.
def results_chart(results: pd.DataFrame, metric: str = "roc_auc") -> plt.Figure:
    res = results[results["model"] != "Majority-class baseline"]
    base = results.loc[results["model"] == "Majority-class baseline", metric].iloc[0]
    sets = list(FEATURE_SETS)
    x = np.arange(len(sets))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for i, (model, color) in enumerate(
        [("Logistic Regression", ORANGE), ("Random Forest", BLUE)]
    ):
        sub = res[res["model"] == model].set_index("features").loc[sets]
        bars = ax.bar(
            x + (i - 0.5) * (width + 0.02),
            sub[metric],
            width,
            yerr=sub[f"{metric}_std"],
            color=color,
            label=model,
            error_kw={"ecolor": TEXT_SECONDARY, "capsize": 3, "linewidth": 1},
        )
        ax.bar_label(
            bars,
            labels=[f"{v:.2f}" for v in sub[metric]],
            padding=12,
            fontsize=9,
            color=TEXT,
        )
    ax.axhline(
        base,
        color=TEXT_SECONDARY,
        linestyle="--",
        linewidth=1,
        label=f"Majority-class baseline ({base:.2f})",
    )
    ax.set_xticks(x, sets)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel(METRIC_NAMES[metric])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(f"{METRIC_NAMES[metric]} by model and feature set", pad=22)
    _subtitle(
        ax,
        f"Mean over {N_FOLDS} stratified cross-validation folds; error bars = 1 standard deviation",
    )
    fig.tight_layout()
    return fig


# Out-of-fold ROC curves for both models on one feature set.
def roc_chart(oof: dict, feature_set: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for model, color in [("Logistic Regression", ORANGE), ("Random Forest", BLUE)]:
        fpr, tpr, _ = roc_curve(oof["y"], oof["proba"][(model, feature_set)])
        ax.plot(fpr, tpr, color=color, linewidth=2, label=model)
    ax.plot(
        [0, 1],
        [0, 1],
        color=TEXT_SECONDARY,
        linestyle="--",
        linewidth=1,
        label="Random guessing",
    )
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title(f"ROC curves: {feature_set}", pad=22)
    _subtitle(ax, "Out-of-fold predictions from 5-fold cross-validation")
    fig.tight_layout()
    return fig


# Side-by-side confusion matrices (out-of-fold, 0.5 threshold) for both models on one
# feature set. Each cell shows the count and the share of that true class.
def confusion_chart(oof: dict, feature_set: str) -> plt.Figure:
    names = ["Blamed by\nothers", "Employer-\nattributed"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    for ax, model in zip(axes, ["Logistic Regression", "Random Forest"]):
        pred = (oof["proba"][(model, feature_set)] >= 0.5).astype(int)
        cm = confusion_matrix(oof["y"], pred, labels=[0, 1])
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=SEQUENTIAL, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{cm[i, j]}\n({share[i, j]:.0%})",
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if share[i, j] > 0.6 else TEXT,
                )
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.grid(False)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(model, fontsize=11)
    fig.suptitle(
        f"Confusion matrices: {feature_set}",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


# Horizontal bars of the largest logistic regression coefficients (blue = toward employer,
# orange = toward blamed).
def coefficient_chart(
    coefs: pd.DataFrame, top_n: int = 15, title: str = ""
) -> plt.Figure:
    top = coefs.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.35 * top_n + 1.6))
    colors = [BLUE if c > 0 else ORANGE for c in top["coefficient"]]
    ax.barh(top["label"], top["coefficient"], color=colors, height=0.65)
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.set_xlabel("Coefficient (standardised log-odds)")
    ax.grid(axis="y", visible=False)
    ax.set_title(title or f"Logistic regression: top {top_n} coefficients", pad=22)
    _subtitle(
        ax, "Blue pushes toward employer-attributed; orange toward blamed by others"
    )
    fig.tight_layout()
    return fig


# Horizontal bars of random forest permutation importance (drop in ROC-AUC when a
# column is shuffled), with fold-to-fold standard deviation as error bars.
def importance_chart(imp: pd.DataFrame, top_n: int = 12, title: str = "") -> plt.Figure:
    top = imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.35 * top_n + 1.6))
    ax.barh(
        top["feature"].map(readable_feature),
        top["importance"],
        xerr=top["std"],
        color=BLUE,
        height=0.65,
        error_kw={"ecolor": TEXT_SECONDARY, "capsize": 2, "linewidth": 1},
    )
    ax.axvline(0, color=TEXT_SECONDARY, linewidth=1)
    ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
    ax.set_xlabel("Drop in ROC-AUC when the column is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title(
        title or f"Random forest: top {top_n} features by permutation importance",
        pad=22,
    )
    _subtitle(
        ax, "Measured on held-out folds; error bars = fold-to-fold standard deviation"
    )
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    cuts, _ = clean()
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    results, oof = evaluate_all(cuts)
    print(results_table(results).to_string(index=False), "\n")

    coefs_struct = logistic_coefficients(cuts, "Structured")
    print("Logistic regression, Structured - top coefficients:")
    print(coefs_struct.head(12).round(3).to_string(index=False), "\n")

    coefs_text = logistic_coefficients(cuts, "+ Tier + Claim text")
    words = coefs_text[coefs_text["source"] == "text"]
    print("Claim-text words most linked to EMPLOYER-attributed:")
    print(", ".join(words.nlargest(15, "coefficient")["feature"]))
    print("Claim-text words most linked to BLAMED by others:")
    print(", ".join(words.nsmallest(15, "coefficient")["feature"]), "\n")

    imp = rf_permutation_importance(cuts, "Structured")
    print("Random forest, Structured - permutation importance:")
    print(imp.head(12).round(4).to_string(index=False))

    FIGURES_DIR.mkdir(exist_ok=True)
    charts = {
        "09_model_roc_auc": results_chart(results),
        "10_roc_curves_structured": roc_chart(oof, "Structured"),
        "11_confusion_structured": confusion_chart(oof, "Structured"),
        "12_lr_coefficients_structured": coefficient_chart(coefs_struct),
        "13_rf_importance_structured": importance_chart(imp),
    }
    for name, fig in charts.items():
        fig.savefig(FIGURES_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved {len(charts)} model charts to {FIGURES_DIR}")
