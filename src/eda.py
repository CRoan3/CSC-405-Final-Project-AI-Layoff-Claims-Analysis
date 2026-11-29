"""Exploratory data analysis charts for the AI Layoffs Register.

Every function takes the cleaned cuts table and returns a matplotlib Figure, so the
Streamlit app can show it with st.pyplot(fig) and save_all() can write it to figures/.

Run directly to regenerate every PNG in figures/: python src/eda.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw without opening windows (works in scripts and Streamlit)

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from cleaning import ROOT, clean, job_family_columns

FIGURES_DIR = ROOT / "figures"
LABEL = "employer_attributed"

# -------
# Styling
# -------
# One colour per meaning, used the same way in every chart.
# Employer-attributed cuts are blue (explicit = dark blue, mixed = light blue, so the two
# read as one group); cuts only blamed on AI by outsiders are orange.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
BLUE = "#2a78d6"
ORANGE = "#eb6834"
EXPLICIT = "#1c5cab"
MIXED = "#86b6ef"
SEQUENTIAL = "Blues"

ATTRIBUTION_COLORS = {"explicit": EXPLICIT, "mixed": MIXED, "blamed": ORANGE}
ATTRIBUTION_NAMES = {
    "explicit": "Employer: AI named explicitly",
    "mixed": "Employer: AI named among other reasons",
    "blamed": "Blamed on AI by outside sources only",
}
LABEL_COLORS = {1: BLUE, 0: ORANGE}
LABEL_NAMES = {1: "Employer-attributed", 0: "Blamed by others"}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT,
        "legend.frameon": False,
    }
)


# Put a short grey subtitle under the bold chart title.
def _subtitle(ax, text: str) -> None:
    ax.text(
        0,
        1.02,
        text,
        transform=ax.transAxes,
        color=TEXT_SECONDARY,
        fontsize=9,
        va="bottom",
    )


# ------
# Charts
# ------
# Share of cuts missing each value. Shows that the two raw size columns are mostly empty
# on their own, but combining them leaves only 15% of cuts with no size.
def missing_values_chart(df: pd.DataFrame) -> plt.Figure:
    cols = {
        "Roles counted": "Roles counted (raw)",
        "Roles reported (not counted)": "Roles reported (raw)",
        "% of workforce": "% of workforce (raw text)",
        "pct_workforce": "% of workforce (parsed number)",
        "layoff_size": "Layoff size (combined)",
    }
    pct = (df[list(cols)].isna().mean() * 100).rename(index=cols).sort_values()
    fig, ax = plt.subplots(figsize=(8, 3.6))
    bars = ax.barh(pct.index, pct.values, color=BLUE, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.0f}%" for v in pct.values], padding=4, color=TEXT)
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel(f"Share of the {len(df)} cuts with no value")
    ax.grid(axis="y", visible=False)
    ax.set_title("Missing values", pad=22)
    _subtitle(ax, "Combining the two size columns leaves 49 cuts (15%) without a size")
    fig.tight_layout()
    return fig


# Number of AI-linked cuts per quarter. The last quarter is partial (register snapshot
# ends October 26, 2026), so it is drawn as a hollow point and labelled.
def cuts_per_quarter_chart(df: pd.DataFrame) -> plt.Figure:
    per_q = df.groupby(df["date"].dt.to_period("Q")).size()
    per_q = per_q.reindex(
        pd.period_range(per_q.index.min(), per_q.index.max(), freq="Q"), fill_value=0
    )
    x = np.arange(len(per_q))
    labels = [f"{p.year} Q{p.quarter}" for p in per_q.index]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(
        x[:-1], per_q.values[:-1], color=BLUE, linewidth=2, marker="o", markersize=5
    )
    ax.plot(x[-2:], per_q.values[-2:], color=BLUE, linewidth=2, linestyle=":")
    ax.plot(
        x[-1],
        per_q.values[-1],
        marker="o",
        markersize=6,
        markerfacecolor=SURFACE,
        markeredgecolor=BLUE,
        markeredgewidth=2,
    )
    ax.annotate(
        f"{per_q.values[-1]} (partial quarter,\nto Oct 26)",
        (x[-1], per_q.values[-1]),
        xytext=(-14, -4),
        textcoords="offset points",
        ha="right",
        va="center",
        color=TEXT_SECONDARY,
        fontsize=9,
    )
    peak = int(np.argmax(per_q.values))
    ax.annotate(
        f"{per_q.values[peak]}",
        (x[peak], per_q.values[peak]),
        xytext=(0, 8),
        textcoords="offset points",
        ha="center",
        color=TEXT,
        fontsize=9,
    )
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylim(0, per_q.max() * 1.25)
    ax.set_ylabel("AI-linked cuts")
    ax.grid(axis="x", visible=False)
    ax.set_title("AI-linked job cuts per quarter, 2023–2026", pad=22)
    _subtitle(ax, f"{len(df)} cuts in total; 12 in 2023 vs 201 in 2026 so far")
    fig.tight_layout()
    return fig


# 100% stacked horizontal bars: within each group (e.g. year or evidence tier), the share
# of cuts that were explicit, mixed or blamed. The number of cuts is shown in each label.
# sort_by_size=True lists the largest groups first (used for sectors, which have no natural order).
def attribution_by_chart(
    df: pd.DataFrame, by: str, title: str, subtitle: str = "", sort_by_size: bool = False
) -> plt.Figure:
    order = ["explicit", "mixed", "blamed"]
    counts = pd.crosstab(df[by], df["Attribution"]).reindex(columns=order, fill_value=0)
    if sort_by_size:
        counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]
        if "Other" in counts.index:  # a catch-all group reads best at the bottom
            counts = counts.loc[[i for i in counts.index if i != "Other"] + ["Other"]]
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    row_labels = [f"{idx}  (n={n})" for idx, n in counts.sum(axis=1).items()]

    fig, ax = plt.subplots(figsize=(9, 0.6 * len(counts) + 2))
    left = np.zeros(len(shares))
    for cat in order:
        vals = shares[cat].to_numpy()
        ax.barh(
            row_labels,
            vals,
            left=left,
            color=ATTRIBUTION_COLORS[cat],
            height=0.6,
            edgecolor=SURFACE,
            linewidth=2,
            label=ATTRIBUTION_NAMES[cat],
        )
        for y, (l, v) in enumerate(zip(left, vals)):
            if v >= 8:  # only label segments wide enough to hold the text
                ax.text(
                    l + v / 2,
                    y,
                    f"{v:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if cat != "mixed" else TEXT,
                )
        left += vals
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_xlabel("Share of cuts")
    ax.grid(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18 - 0.02 * (6 - len(counts))),
        ncol=3,
        fontsize=8.5,
    )
    ax.set_title(title, pad=22)
    if subtitle:
        _subtitle(ax, subtitle)
    fig.tight_layout()
    return fig


# Heatmap: for each job family, the share of its cuts that were explicit, mixed or
# blamed. Rows are sorted by how often each family is cut. A cut can name several
# families, so the row counts add up to more than 320.
def job_family_heatmap(df: pd.DataFrame) -> plt.Figure:
    order = ["explicit", "mixed", "blamed"]
    rows = []
    for col in job_family_columns(df):
        sub = df[df[col] == 1]
        counts = sub["Attribution"].value_counts().reindex(order, fill_value=0)
        name = (
            col.removeprefix("jf_").replace("_", " ").capitalize().replace(" it", " IT")
        )
        rows.append(
            {
                "family": f"{name}  (n={len(sub)})",
                "n": len(sub),
                **(counts / len(sub) * 100),
            }
        )
    table = (
        pd.DataFrame(rows).sort_values("n", ascending=False).set_index("family")[order]
    )

    fig, ax = plt.subplots(figsize=(8.5, 6))
    im = ax.imshow(table.to_numpy(), cmap=SEQUENTIAL, vmin=0, vmax=100, aspect="auto")
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = table.iat[i, j]
            ax.text(
                j,
                i,
                f"{v:.0f}%",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if v > 60 else TEXT,
            )
    ax.set_xticks(
        range(3), ["Explicit\n(employer)", "Mixed\n(employer)", "Blamed\n(outsiders)"]
    )
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(length=0)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cbar = fig.colorbar(
        im, ax=ax, fraction=0.04, pad=0.02, format=mticker.PercentFormatter()
    )
    cbar.outline.set_visible(False)
    cbar.set_label("Share of that family's cuts", color=TEXT_SECONDARY)
    ax.set_title("Who attributed the cut to AI, by job family", pad=22)
    _subtitle(
        ax, "Each row sums to 100%. Rows with small n (bottom three) are unreliable"
    )
    fig.tight_layout()
    return fig


# Two histograms side by side: raw layoff size (heavily right-skewed) and log size
# (roughly symmetric). Shows why the analysis uses log(size) instead of dropping outliers.
def size_distribution_chart(df: pd.DataFrame) -> plt.Figure:
    sizes = df["layoff_size"].dropna()
    upper = df.attrs.get("iqr_bounds", {}).get("upper")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.hist(sizes, bins=40, color=BLUE, edgecolor=SURFACE, linewidth=1)
    if upper:
        ax1.axvline(upper, color=TEXT_SECONDARY, linestyle="--", linewidth=1)
        ax1.annotate(
            f"IQR outlier cut-off\n({upper:,.0f} roles)",
            (upper, ax1.get_ylim()[1] * 0.8),
            xytext=(8, 0),
            textcoords="offset points",
            fontsize=8.5,
            color=TEXT_SECONDARY,
        )
    ax1.set_xlabel("Layoff size (roles)")
    ax1.set_ylabel("Number of cuts")
    ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_title("Raw size: heavily right-skewed", fontsize=11)

    bins = np.logspace(np.log10(sizes.min()), np.log10(sizes.max()), 25)
    ax2.hist(sizes, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1)
    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax2.axvline(sizes.median(), color=TEXT_SECONDARY, linestyle="--", linewidth=1)
    ax2.annotate(
        f"median {sizes.median():,.0f}",
        (sizes.median(), ax2.get_ylim()[1] * 0.92),
        xytext=(6, 0),
        textcoords="offset points",
        fontsize=8.5,
        color=TEXT_SECONDARY,
    )
    ax2.set_xlabel("Layoff size (roles, log scale)")
    ax2.set_title("Log scale: roughly symmetric", fontsize=11)

    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
    fig.suptitle(
        f"Distribution of layoff size ({len(sizes)} cuts with a known size)",
        x=0.01,
        ha="left",
        fontweight="bold",
        fontsize=12,
    )
    fig.tight_layout()
    return fig


# Box plots of layoff size (log scale) for employer-attributed vs blamed cuts, with every
# cut drawn as a dot. The near-identical boxes match the Mann–Whitney result.
def size_by_attribution_chart(df: pd.DataFrame) -> plt.Figure:
    sized = df.dropna(subset=["layoff_size"])
    groups = [1, 0]
    data = [sized.loc[sized[LABEL] == g, "layoff_size"] for g in groups]
    rng = np.random.default_rng(405)  # fixed seed so the jitter is reproducible

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.boxplot(
        data,
        orientation="horizontal",
        widths=0.5,
        showfliers=False,
        medianprops={"color": TEXT, "linewidth": 2},
        boxprops={"color": TEXT_SECONDARY},
        whiskerprops={"color": TEXT_SECONDARY},
        capprops={"color": TEXT_SECONDARY},
    )
    for i, (g, vals) in enumerate(zip(groups, data), start=1):
        y = i + rng.uniform(-0.18, 0.18, len(vals))
        ax.scatter(
            vals,
            y,
            s=14,
            color=LABEL_COLORS[g],
            alpha=0.55,
            edgecolors="none",
            zorder=3,
        )
        ax.annotate(
            f"median {vals.median():,.0f}",
            (vals.median(), i + 0.3),
            ha="center",
            fontsize=8.5,
            color=TEXT_SECONDARY,
        )
    ax.set_yticks(
        [1, 2], [f"{LABEL_NAMES[g]}\n(n={len(d)})" for g, d in zip(groups, data)]
    )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("Layoff size (roles, log scale)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Layoff size by who attributed the cut to AI", pad=22)
    _subtitle(ax, "Boxes show the middle 50% of cuts; each dot is one cut")
    fig.tight_layout()
    return fig


# Scatter of layoff size (log scale) against % of workforce cut, coloured by attribution,
# with a least-squares trend line on log(size). Bigger cuts tend to be a smaller share.
def size_vs_pct_chart(df: pd.DataFrame) -> plt.Figure:
    both = df.dropna(subset=["layoff_size", "pct_workforce"])
    fig, ax = plt.subplots(figsize=(8, 5))
    for g in [1, 0]:
        sub = both[both[LABEL] == g]
        ax.scatter(
            sub["layoff_size"],
            sub["pct_workforce"],
            s=28,
            color=LABEL_COLORS[g],
            alpha=0.75,
            edgecolors=SURFACE,
            linewidths=1,
            label=f"{LABEL_NAMES[g]} (n={len(sub)})",
        )
    slope, intercept = np.polyfit(
        np.log10(both["layoff_size"]), both["pct_workforce"], 1
    )
    xs = np.logspace(
        np.log10(both["layoff_size"].min()), np.log10(both["layoff_size"].max()), 50
    )
    ax.plot(
        xs,
        intercept + slope * np.log10(xs),
        color=TEXT_SECONDARY,
        linewidth=2,
        linestyle="--",
        label="Linear trend on log(size)",
    )
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, None)
    ax.set_xlabel("Layoff size (roles, log scale)")
    ax.set_ylabel("Share of workforce cut")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Bigger layoffs cut a smaller share of the workforce", pad=22)
    _subtitle(ax, f"{len(both)} cuts with both a size and a percentage")
    fig.tight_layout()
    return fig


# --------------
# Saving figures
# --------------
# Build every EDA chart, save each as a PNG in figures/, and return {filename: Figure}.
def save_all(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> dict[str, plt.Figure]:
    out_dir.mkdir(exist_ok=True)
    figures = {
        "01_missing_values": missing_values_chart(df),
        "02_cuts_per_quarter": cuts_per_quarter_chart(df),
        "03_attribution_by_year": attribution_by_chart(
            df,
            "year",
            "Who attributed the cut to AI, by year",
            "The employer's share stays near three-quarters every year",
        ),
        "04_attribution_by_tier": attribution_by_chart(
            df,
            "Evidence tier",
            "Who attributed the cut to AI, by evidence tier",
            "Tier 1 = filings and company statements; Tier 3 = outside reporting only",
        ),
        "04b_attribution_by_sector": attribution_by_chart(
            df,
            "sector_group",
            "Who attributed the cut to AI, by sector",
            "Sector groups from the AI-assisted mapping, reviewed and modified by hand",
            sort_by_size=True,
        ),
        "05_job_family_heatmap": job_family_heatmap(df),
        "06_size_distribution": size_distribution_chart(df),
        "07_size_by_attribution": size_by_attribution_chart(df),
        "08_size_vs_pct_workforce": size_vs_pct_chart(df),
    }
    for name, fig in figures.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return figures


if __name__ == "__main__":
    cuts, _ = clean()
    saved = save_all(cuts)
    print(f"Saved {len(saved)} figures to {FIGURES_DIR}:")
    for name in saved:
        print(f"  {name}.png")
