"""Exploratory Data Analysis of the Addis Ababa Road Traffic Accident (RTA) Dataset.

Generates summary statistics, data-quality cleaning metrics, chi-square tests of
independence for severity risk factors, and 5 publication-quality charts saved
to the ``outputs/`` directory.

Usage:
    python rta_accidents_analysis.py          # save charts headlessly
    python rta_accidents_analysis.py --show   # save charts and display interactively
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib

SHOW_PLOTS = "--show" in sys.argv
if not SHOW_PLOTS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from scipy.stats import chi2_contingency
except ImportError:
    chi2_contingency = None


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "RTA_Dataset.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

SEVERITY_ORDER = ["Slight Injury", "Serious Injury", "Fatal injury"]
SEVERITY_COLORS = {
    "Slight Injury": "#4E79A7",
    "Serious Injury": "#F28E2B",
    "Fatal injury": "#E15759",
}

PRIMARY_COLOR = "#3B6E8C"
ACCENT_COLOR = "#D95F02"
SECONDARY_ACCENT = "#E6AB02"
MUTED_COLOR = "#9AA5B1"


def configure_style() -> None:
    """Apply a clean, consistent publication-quality matplotlib/seaborn theme."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#CBD2D9",
            "axes.linewidth": 0.8,
            "grid.color": "#E4E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CBD2D9",
        }
    )


def load_and_clean(data_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the RTA CSV, fix known string artifacts, trim whitespace, and parse Time."""
    df = pd.read_csv(data_path)
    report: dict = {
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "corrupted_rows": 0,
        "corrupted_occurrences": 0,
        "whitespace_rows_by_col": {},
        "internal_space_rows_by_col": {},
    }

    # 1. Fix upstream find-and-replace corruption ("na" -> "Not a Pedestrian")
    #    that turned "stationary" into "statioNot a Pedestrianry".
    bad_token = "statioNot a Pedestrianry"
    good_token = "stationary"
    ped_col = "Pedestrian_movement"
    ped_series = df[ped_col].astype(str)
    bad_mask = ped_series.str.contains(bad_token, regex=False, na=False)
    report["corrupted_rows"] = int(bad_mask.sum())
    report["corrupted_occurrences"] = int(ped_series.str.count(re.escape(bad_token)).sum())
    df[ped_col] = ped_series.str.replace(bad_token, good_token, regex=False)

    # 2. Clean leading/trailing and repeated internal whitespace across string columns.
    obj_cols = df.select_dtypes(include="object").columns
    for col in obj_cols:
        non_null = df[col].notna()
        original = df.loc[non_null, col]

        edge_ws = original != original.str.strip()
        if edge_ws.any():
            report["whitespace_rows_by_col"][col] = int(edge_ws.sum())

        stripped = original.str.strip()
        double_ws = stripped.str.contains(r"\s{2,}", regex=True)
        if double_ws.any():
            report["internal_space_rows_by_col"][col] = int(double_ws.sum())

        df.loc[non_null, col] = stripped.str.replace(r"\s{2,}", " ", regex=True)

    # 3. Parse Time with explicit format (single-digit hours like '1:06:00' are valid).
    parsed_time = pd.to_datetime(df["Time"], format="%H:%M:%S", errors="raise")
    df["hour"] = parsed_time.dt.hour
    df["severe_or_fatal"] = df["Accident_severity"].isin(["Serious Injury", "Fatal injury"])
    report["time_nat_count"] = int(parsed_time.isna().sum())

    return df, report


def print_section(title: str) -> None:
    """Print a clean section divider to stdout."""
    print(f"\n{'=' * 72}")
    print(title)
    print("=" * 72)


def print_overview_and_cleaning(df: pd.DataFrame, report: dict) -> None:
    """Print complete dataset inspection, cleaning summary, and missing value table."""
    print_section("DATASET OVERVIEW & DATA CLEANING SUMMARY")
    print(f"Dataset file        : {DATA_PATH.name}")
    print(f"Shape               : {report['rows']:,} rows x {report['cols']} columns")
    print(f"Duplicate rows      : {report['duplicates']}")
    print(f"Time parse NaTs     : {report['time_nat_count']} (parsed with format='%H:%M:%S')")
    print(
        "Corruption fixed    : 'statioNot a Pedestrianry' -> 'stationary' in "
        f"Pedestrian_movement ({report['corrupted_rows']:,} rows, "
        f"{report['corrupted_occurrences']:,} occurrences)"
    )

    if report["whitespace_rows_by_col"]:
        print("Leading/trailing whitespace trimmed:")
        for col, count in report["whitespace_rows_by_col"].items():
            print(f"  - {col}: {count:,} rows")
    if report["internal_space_rows_by_col"]:
        print("Repeated internal whitespace collapsed:")
        for col, count in report["internal_space_rows_by_col"].items():
            print(f"  - {col}: {count:,} rows")

    print("\nMissing Values (columns with nulls > 0):")
    null_counts = df.isna().sum()
    null_table = (
        pd.DataFrame(
            {
                "missing_count": null_counts[null_counts > 0],
                "missing_pct": (null_counts[null_counts > 0] / len(df) * 100).round(2),
            }
        )
        .sort_values("missing_count", ascending=False)
    )
    print(null_table.to_string())
    print(f"Total columns with missing values: {len(null_table)} / {report['cols']}")

    print("\nNumerical Summary Statistics:")
    print(df[["Number_of_vehicles_involved", "Number_of_casualties", "hour"]].describe().round(2).to_string())


def print_descriptive_insights(df: pd.DataFrame) -> None:
    """Print severity breakdown, peak hours, top days, causes, areas, and conditions."""
    n = len(df)

    print_section("KEY DESCRIPTIVE INSIGHTS")

    print("Accident Severity Breakdown:")
    for sev in SEVERITY_ORDER:
        cnt = int((df["Accident_severity"] == sev).sum())
        print(f"  - {sev:<15}: {cnt:>6,} ({cnt / n * 100:5.2f}%)")
    sf_cnt = int(df["severe_or_fatal"].sum())
    print(f"  - Serious + Fatal: {sf_cnt:>6,} ({sf_cnt / n * 100:5.2f}%)")

    print("\nTop 5 Peak Accident Hours:")
    for hr, cnt in df["hour"].value_counts().head(5).items():
        print(f"  - {hr:02d}:00 - {hr:02d}:59 : {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nLowest Accident Hour:")
    low_hr = int(df["hour"].value_counts().idxmin())
    low_cnt = int(df["hour"].value_counts().min())
    print(f"  - {low_hr:02d}:00 - {low_hr:02d}:59 : {low_cnt:>5,} ({low_cnt / n * 100:5.2f}%)")

    print("\nAccidents by Day of Week (Mon-Sun):")
    day_counts = df["Day_of_week"].value_counts().reindex(DAY_ORDER)
    for day, cnt in day_counts.items():
        print(f"  - {day:<10}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nTop 10 Causes of Accident:")
    for cause, cnt in df["Cause_of_accident"].value_counts().head(10).items():
        print(f"  - {cause:<38}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nTop 10 Areas Where Accidents Occurred (cleaned):")
    for area, cnt in df["Area_accident_occured"].fillna("Missing").value_counts().head(10).items():
        print(f"  - {area:<32}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nTop 5 Types of Collision:")
    for col_type, cnt in df["Type_of_collision"].fillna("Missing").value_counts().head(5).items():
        print(f"  - {col_type:<38}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nTop 5 Types of Junction:")
    for junc, cnt in df["Types_of_Junction"].fillna("Missing").value_counts().head(5).items():
        print(f"  - {junc:<16}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nRoad Surface Conditions:")
    for cond, cnt in df["Road_surface_conditions"].value_counts().items():
        print(f"  - {cond:<22}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nWeather Conditions:")
    for cond, cnt in df["Weather_conditions"].value_counts().items():
        print(f"  - {cond:<22}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")

    print("\nLight Conditions:")
    for cond, cnt in df["Light_conditions"].value_counts().items():
        print(f"  - {cond:<25}: {cnt:>5,} ({cnt / n * 100:5.2f}%)")


def _chi_square_stat(contingency: pd.DataFrame) -> tuple[float, int, float, float | None]:
    """Compute chi-square statistic, dof, min expected count, and optional p-value."""
    observed = contingency.to_numpy(dtype=float)
    row_sums = observed.sum(axis=1, keepdims=True)
    col_sums = observed.sum(axis=0, keepdims=True)
    expected = (row_sums @ col_sums) / observed.sum()
    chi2 = float(((observed - expected) ** 2 / np.where(expected > 0, expected, 1.0)).sum())
    dof = int((observed.shape[0] - 1) * (observed.shape[1] - 1))
    min_expected = float(expected.min())

    p_value = None
    if chi2_contingency is not None:
        _, p_val, _, _ = chi2_contingency(observed)
        p_value = float(p_val)

    return chi2, dof, min_expected, p_value


def print_severity_risk_analysis(df: pd.DataFrame) -> None:
    """Print chi-square tests and Serious/Fatal injury rates across key factors."""
    print_section("SEVERITY RISK ANALYSIS (CHI-SQUARE & SERIOUS/FATAL RATES)")
    if chi2_contingency is None:
        print("Note: scipy not installed; reporting chi-square statistic without p-value.")
    else:
        print("Note: Exact p-values computed via scipy.stats.chi2_contingency.")

    factors = [
        "Light_conditions",
        "Weather_conditions",
        "Road_surface_conditions",
        "Types_of_Junction",
        "Number_of_vehicles_involved",
        "Day_of_week",
    ]

    for col in factors:
        series = df[col].fillna("Missing").astype(str)
        ct = pd.crosstab(series, df["Accident_severity"]).reindex(columns=SEVERITY_ORDER, fill_value=0)
        chi2, dof, min_exp, p_val = _chi_square_stat(ct)

        p_str = f", p = {p_val:.4e}" if p_val is not None else ""
        sparse_note = f" [sparse cells: min expected = {min_exp:.2f}]" if min_exp < 5 else ""
        print(f"\n{col}  (chi2 = {chi2:.2f}, dof = {dof}{p_str}){sparse_note}")

        stats = (
            df.assign(_group=series)
            .groupby("_group", sort=False)
            .agg(
                total=("Accident_severity", "size"),
                serious=("Accident_severity", lambda s: int((s == "Serious Injury").sum())),
                fatal=("Accident_severity", lambda s: int((s == "Fatal injury").sum())),
                sf_count=("severe_or_fatal", "sum"),
            )
            .sort_values("total", ascending=False)
        )
        stats["fatal_pct"] = (stats["fatal"] / stats["total"] * 100).round(2)
        stats["sf_pct"] = (stats["sf_count"] / stats["total"] * 100).round(2)
        print(
            stats[["total", "serious", "fatal", "sf_count", "fatal_pct", "sf_pct"]]
            .rename(
                columns={
                    "total": "n",
                    "sf_count": "serious+fatal",
                    "fatal_pct": "fatal_%",
                    "sf_pct": "serious+fatal_%",
                }
            )
            .to_string()
        )


def _plot_horizontal_counts(
    ax: plt.Axes,
    series: pd.Series,
    total_n: int,
    title: str,
    xlabel: str,
    top_k: int | None = None,
    color: str = PRIMARY_COLOR,
    highlight_first: bool = True,
) -> None:
    """Plot a sorted horizontal bar chart with count and percentage annotations."""
    counts = series.value_counts()
    if top_k is not None:
        counts = counts.head(top_k)
    counts = counts.iloc[::-1]  # largest on top

    colors = []
    for idx, label in enumerate(counts.index):
        if label == "Missing":
            colors.append(MUTED_COLOR)
        elif highlight_first and idx == len(counts) - 1:
            colors.append(ACCENT_COLOR)
        else:
            colors.append(color)

    bars = ax.barh(counts.index.astype(str), counts.values, color=colors, edgecolor="none", height=0.68)
    max_val = float(counts.max())
    ax.set_xlim(0, max_val * 1.30)

    for bar, val in zip(bars, counts.values):
        pct = val / total_n * 100
        ax.text(
            val + max_val * 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.3,
            color="#243B53",
        )

    ax.set_title(title, pad=10)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, top=True, right=True)


def save_or_show(fig: plt.Figure, filename: str) -> Path:
    """Save figure to outputs/ and optionally display interactively."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / filename
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    if SHOW_PLOTS:
        plt.show()
    plt.close(fig)
    return out_path


def plot_accidents_by_time(df: pd.DataFrame) -> Path:
    """Chart 1: Accidents by Hour of Day and Day of Week (Mon-Sun)."""
    n = len(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    # Left: Hour of Day
    hour_counts = df["hour"].value_counts().reindex(range(24), fill_value=0)
    hour_colors = [
        ACCENT_COLOR if h == 17 else (SECONDARY_ACCENT if h == 8 else PRIMARY_COLOR)
        for h in hour_counts.index
    ]
    bars = axes[0].bar(hour_counts.index, hour_counts.values, color=hour_colors, width=0.78)
    axes[0].set_title("Accidents by Hour of Day (Peak Rush Hours Highlighted)", pad=10)
    axes[0].set_xlabel("Hour of Day (00:00 - 23:00)")
    axes[0].set_ylabel("Number of Accidents")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=30, ha="right")
    axes[0].set_ylim(0, hour_counts.max() * 1.18)
    axes[0].grid(axis="y", visible=True)
    axes[0].grid(axis="x", visible=False)

    # Annotate morning and evening peaks
    axes[0].annotate(
        f"Morning Peak\n08:00 ({hour_counts.loc[8]:,})",
        xy=(8, hour_counts.loc[8]),
        xytext=(5.2, hour_counts.loc[8] + 220),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#7C5A00",
        arrowprops={"arrowstyle": "->", "color": "#7C5A00", "lw": 1.1},
    )
    axes[0].annotate(
        f"Evening Peak\n17:00 ({hour_counts.loc[17]:,})",
        xy=(17, hour_counts.loc[17]),
        xytext=(17.0, hour_counts.loc[17] + 100),
        ha="center",
        fontsize=8.3,
        fontweight="bold",
        color="#9C3D00",
    )
    sns.despine(ax=axes[0], top=True, right=True)

    # Right: Day of Week (Mon-Sun)
    day_counts = df["Day_of_week"].value_counts().reindex(DAY_ORDER)
    peak_day = day_counts.idxmax()
    day_colors = [ACCENT_COLOR if d == peak_day else PRIMARY_COLOR for d in day_counts.index]
    d_bars = axes[1].bar(
        [d[:3] for d in day_counts.index], day_counts.values, color=day_colors, width=0.66
    )
    axes[1].set_title("Accidents by Day of Week (Mon-Sun)", pad=10)
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Number of Accidents")
    axes[1].set_ylim(0, day_counts.max() * 1.18)
    axes[1].grid(axis="y", visible=True)
    axes[1].grid(axis="x", visible=False)

    for bar, val in zip(d_bars, day_counts.values):
        pct = val / n * 100
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            val + day_counts.max() * 0.02,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            color="#243B53",
        )
    sns.despine(ax=axes[1], top=True, right=True)

    fig.suptitle(
        f"Temporal Distribution of Addis Ababa Road Traffic Accidents (n = {n:,})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_or_show(fig, "accidents_by_time.png")


def plot_environmental_conditions(df: pd.DataFrame) -> Path:
    """Chart 2: Road Surface Conditions and Weather Conditions."""
    n = len(df)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))

    _plot_horizontal_counts(
        axes[0],
        df["Road_surface_conditions"],
        n,
        title="Accidents by Road Surface Conditions",
        xlabel="Number of Accidents",
    )
    _plot_horizontal_counts(
        axes[1],
        df["Weather_conditions"],
        n,
        title="Accidents by Weather Conditions",
        xlabel="Number of Accidents",
    )

    fig.suptitle(
        f"Environmental Conditions During Accidents (n = {n:,})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_or_show(fig, "environmental_conditions.png")


def plot_collision_and_junction(df: pd.DataFrame) -> Path:
    """Chart 3: Type of Collision and Types of Junction (including Missing)."""
    n = len(df)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))

    _plot_horizontal_counts(
        axes[0],
        df["Type_of_collision"].fillna("Missing"),
        n,
        title="Accidents by Type of Collision (155 Missing)",
        xlabel="Number of Accidents",
    )
    _plot_horizontal_counts(
        axes[1],
        df["Types_of_Junction"].fillna("Missing"),
        n,
        title="Accidents by Types of Junction (887 Missing)",
        xlabel="Number of Accidents",
    )

    fig.suptitle(
        f"Collision Mechanics & Junction Configurations (n = {n:,})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_or_show(fig, "collision_and_junction.png")


def _plot_normalized_severity(
    ax: plt.Axes,
    df: pd.DataFrame,
    group_col: str,
    title: str,
    order: list | None = None,
) -> None:
    """Plot a 100% stacked horizontal bar chart of accident severity per category."""
    ct = (
        pd.crosstab(df[group_col].astype(str), df["Accident_severity"])
        .reindex(columns=SEVERITY_ORDER, fill_value=0)
    )
    totals = ct.sum(axis=1)
    pct = ct.div(totals, axis=0) * 100
    pct["sf_rate"] = pct["Serious Injury"] + pct["Fatal injury"]

    if order is not None:
        order_str = [str(x) for x in order if str(x) in pct.index]
        pct = pct.loc[order_str[::-1]]
        totals = totals.loc[order_str[::-1]]
    else:
        pct = pct.sort_values("sf_rate", ascending=True)
        totals = totals.loc[pct.index]

    y_labels = [f"{idx}\n(n={int(totals.loc[idx]):,})" for idx in pct.index]
    left = np.zeros(len(pct))

    for sev in SEVERITY_ORDER:
        vals = pct[sev].to_numpy()
        ax.barh(y_labels, vals, left=left, color=SEVERITY_COLORS[sev], height=0.62, label=sev)
        left += vals

    # Annotate combined Serious + Fatal rate cleanly to the right of each bar
    for i, sf in enumerate(pct["sf_rate"].to_numpy()):
        ax.text(
            101.2,
            i,
            f"{sf:.1f}% S+F",
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold",
            color="#B42318" if sf >= 20 else "#243B53",
        )

    ax.set_xlim(0, 120)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Share of Accidents (%)")
    ax.set_title(title, pad=10)
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
    sns.despine(ax=ax, top=True, right=True)


def plot_severity_breakdown(df: pd.DataFrame) -> Path:
    """Chart 4: Overall Severity + Normalized Severity Rate by Light & Vehicles Involved."""
    n = len(df)
    fig = plt.figure(figsize=(15.5, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.85, 1.45], hspace=0.48, wspace=0.42)

    # Top row: Overall Accident Severity distribution
    ax_top = fig.add_subplot(gs[0, :])
    sev_counts = df["Accident_severity"].value_counts().reindex(SEVERITY_ORDER)[::-1]
    colors = [SEVERITY_COLORS[s] for s in sev_counts.index]
    bars = ax_top.barh(sev_counts.index, sev_counts.values, color=colors, height=0.58)
    ax_top.set_xlim(0, sev_counts.max() * 1.18)
    for bar, val in zip(bars, sev_counts.values):
        ax_top.text(
            val + sev_counts.max() * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,} ({val / n * 100:.2f}%)",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#243B53",
        )
    ax_top.set_title("Overall Accident Severity Distribution", pad=10)
    ax_top.set_xlabel("Number of Accidents")
    ax_top.grid(axis="x", visible=True)
    ax_top.grid(axis="y", visible=False)
    sns.despine(ax=ax_top, top=True, right=True)

    # Bottom left: Light conditions (ordered by Serious+Fatal rate)
    ax_left = fig.add_subplot(gs[1, 0])
    _plot_normalized_severity(
        ax_left,
        df,
        group_col="Light_conditions",
        title="Severity Mix by Light Conditions\n(Unlit darkness: 28.1% Serious+Fatal)",
    )

    # Bottom right: Number of vehicles involved (ordered numerically)
    ax_right = fig.add_subplot(gs[1, 1])
    veh_order = sorted(df["Number_of_vehicles_involved"].unique().tolist())
    _plot_normalized_severity(
        ax_right,
        df,
        group_col="Number_of_vehicles_involved",
        title="Severity Mix by Vehicles Involved\n(1-vehicle: 28.2% vs 2-vehicle: 12.8% S+F)",
        order=veh_order,
    )

    # Shared legend placed neatly below the suptitle with breathing room
    handles, labels = ax_left.get_legend_handles_labels()
    fig.subplots_adjust(top=0.84)
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
        ncol=3,
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(
        f"Accident Severity & Risk-Factor Breakdown (n = {n:,} | S+F = Serious + Fatal Injury)",
        fontsize=14,
        fontweight="bold",
        y=1.015,
    )
    return save_or_show(fig, "severity_breakdown.png")


def plot_top_causes_and_areas(df: pd.DataFrame) -> Path:
    """Chart 5: Top 10 Causes of Accident and Top 10 Areas Occurred (cleaned)."""
    n = len(df)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.0))

    _plot_horizontal_counts(
        axes[0],
        df["Cause_of_accident"],
        n,
        title="Top 10 Causes of Accident",
        xlabel="Number of Accidents",
        top_k=10,
    )
    _plot_horizontal_counts(
        axes[1],
        df["Area_accident_occured"].fillna("Missing"),
        n,
        title="Top 10 Areas Where Accidents Occurred (Cleaned)",
        xlabel="Number of Accidents",
        top_k=10,
    )

    fig.suptitle(
        f"Leading Accident Causes & Locations (n = {n:,})",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return save_or_show(fig, "top_causes_and_areas.png")


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="EDA and visualization for the Addis Ababa Road Traffic Accident (RTA) dataset."
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively in addition to saving them to outputs/.",
    )
    return parser.parse_args()


def main() -> int:
    parse_args()
    if not DATA_PATH.exists():
        print(f"Error: dataset not found at {DATA_PATH}", file=sys.stderr)
        return 1

    configure_style()
    df, report = load_and_clean(DATA_PATH)

    print_overview_and_cleaning(df, report)
    print_descriptive_insights(df)
    print_severity_risk_analysis(df)

    print_section("SAVING VISUALIZATIONS")
    saved_paths = [
        plot_accidents_by_time(df),
        plot_environmental_conditions(df),
        plot_collision_and_junction(df),
        plot_severity_breakdown(df),
        plot_top_causes_and_areas(df),
    ]
    for path in saved_paths:
        size_kb = path.stat().st_size / 1024
        print(f"  Saved: {path.relative_to(BASE_DIR)} ({size_kb:.1f} KB)")

    print("\nAnalysis complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
