"""Cobaltdesk Paid Media Performance & Qualitative Insights Report.

Cleans raw Meta Ads and Google Ads daily exports, audits data quality issues
(duplicate dates and missing days), computes multi-dimensional KPIs, runs
statistical significance tests on qualitative segments, and generates an
executive-ready visual report.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
CHARTS_DIR = OUTPUT_DIR / "charts"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#D0D7DE",
        "axes.grid": True,
        "grid.color": "#EAECEF",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.parse_math": False,
    }
)

META_COLOR = "#1877F2"
GOOGLE_COLOR = "#EA4335"
ACCENT_GREEN = "#1A7F37"
ACCENT_AMBER = "#BF8700"
ACCENT_SLATE = "#57606A"


def two_proportion_z_test(conv_a: float, n_a: float, conv_b: float, n_b: float) -> dict[str, float]:
    """Run a two-sided two-proportion z-test comparing two conversion or click rates.

    Args:
        conv_a: Success count (e.g., clicks or conversions) for group A.
        n_a: Trial count (e.g., impressions or clicks) for group A.
        conv_b: Success count for group B.
        n_b: Trial count for group B.

    Returns:
        Dictionary with `z_stat` and two-sided `p_value`.
    """
    if n_a <= 0 or n_b <= 0:
        return {"z_stat": float("nan"), "p_value": float("nan")}
    p1 = conv_a / n_a
    p2 = conv_b / n_b
    # Pooled proportion under the null hypothesis (p1 == p2).
    p_pool = (conv_a + conv_b) / (n_a + n_b)
    se = np.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    if se == 0:
        return {"z_stat": 0.0, "p_value": 1.0}
    z_stat = float((p1 - p2) / se)
    p_value = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {"z_stat": z_stat, "p_value": p_value}


def welch_and_mannwhitney(a: pd.Series, b: pd.Series) -> dict[str, float]:
    """Compare two continuous metric distributions using parametric and non-parametric tests.

    Runs both Welch's unequal-variance t-test (sensitive to mean differences) and
    the two-sided Mann-Whitney U test (robust to skewed daily ROAS / lead-value
    outliers).

    Args:
        a: Numeric series for group A (e.g., daily ROAS or value per lead).
        b: Numeric series for group B.

    Returns:
        Dictionary containing `t_stat`, `t_p_value`, `u_stat`, and `u_p_value`.
    """
    a_clean = a.dropna().astype(float)
    b_clean = b.dropna().astype(float)
    if len(a_clean) < 2 or len(b_clean) < 2:
        return {"t_stat": float("nan"), "t_p_value": float("nan"), "u_stat": float("nan"), "u_p_value": float("nan")}
    t_res = stats.ttest_ind(a_clean, b_clean, equal_var=False)
    u_res = stats.mannwhitneyu(a_clean, b_clean, alternative="two-sided")
    return {
        "t_stat": float(t_res.statistic),
        "t_p_value": float(t_res.pvalue),
        "u_stat": float(u_res.statistic),
        "u_p_value": float(u_res.pvalue),
    }


def classify_meta_creative(ad_name: str) -> str:
    """Map raw Meta ad names to qualitative creative format buckets.

    Order matters: lead magnet guides and social-proof quotes are separated from
    generic static ads so downstream analysis can isolate format vs. offer effects.

    Args:
        ad_name: Raw `Ad name` string from the Meta Ads export.

    Returns:
        Normalized creative format label.
    """
    name = ad_name.lower()
    if "guide cover" in name:
        return "Lead Magnet (Guide)"
    if "video" in name or "walkthrough" in name:
        return "Video"
    if "carousel" in name:
        return "Carousel"
    if "customer quote" in name:
        return "Social Proof (Quote)"
    return "Static"


def load_and_audit() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load raw Meta and Google CSV exports, audit data quality, and standardize schemas.

    Detects and removes exact duplicate rows (on date + campaign + ad group/creative),
    identifies missing calendar days in the reporting window, and renames platform
    columns to a unified schema so both sources can be analyzed together.

    Returns:
        Tuple of `(meta_clean, google_clean, audit_summary)`.
    """
    meta_raw = pd.read_csv(DATA_DIR / "meta_ads.csv")
    google_raw = pd.read_csv(DATA_DIR / "google_ads.csv")

    meta_raw["date"] = pd.to_datetime(meta_raw["Reporting starts"])
    google_raw["date"] = pd.to_datetime(google_raw["Day"])

    # Identify exact duplicate daily grain rows (e.g., Feb 3-6 appended at export tail).
    meta_dup_mask = meta_raw.duplicated(
        subset=["date", "Campaign name", "Ad set name", "Ad name"], keep="first"
    )
    google_dup_mask = google_raw.duplicated(
        subset=["date", "Campaign", "Campaign type", "Ad group"], keep="first"
    )

    meta_dup_dates = sorted(meta_raw.loc[meta_dup_mask, "date"].dt.strftime("%Y-%m-%d").unique().tolist())
    google_dup_dates = sorted(google_raw.loc[google_dup_mask, "date"].dt.strftime("%Y-%m-%d").unique().tolist())

    meta_clean = meta_raw.loc[~meta_dup_mask].copy()
    google_clean = google_raw.loc[~google_dup_mask].copy()

    # Check completeness against the full calendar span between min and max date.
    full_range = pd.date_range(
        min(meta_clean["date"].min(), google_clean["date"].min()),
        max(meta_clean["date"].max(), google_clean["date"].max()),
        freq="D",
    )
    meta_missing = sorted(
        pd.Index(full_range).difference(pd.DatetimeIndex(meta_clean["date"].unique())).strftime("%Y-%m-%d").tolist()
    )
    google_missing = sorted(
        pd.Index(full_range).difference(pd.DatetimeIndex(google_clean["date"].unique())).strftime("%Y-%m-%d").tolist()
    )

    # Normalize Meta columns into the shared cross-channel schema.
    meta_clean = meta_clean.rename(
        columns={
            "Campaign name": "campaign",
            "Ad set name": "ad_group",
            "Ad name": "creative",
            "Impressions": "impressions",
            "Link clicks": "clicks",
            "Amount spent (USD)": "spend",
            "Leads": "conversions",
            "Leads conversion value": "conv_value",
        }
    )
    meta_clean["platform"] = "Meta Ads"
    meta_clean["creative_format"] = meta_clean["creative"].apply(classify_meta_creative)

    # Normalize Google columns into the shared cross-channel schema.
    google_clean = google_clean.rename(
        columns={
            "Campaign": "campaign",
            "Campaign type": "campaign_type",
            "Ad group": "ad_group",
            "Impressions": "impressions",
            "Clicks": "clicks",
            "Cost": "spend",
            "Conversions": "conversions",
            "Conv. value": "conv_value",
        }
    )
    google_clean["platform"] = "Google Ads"
    google_clean["creative"] = google_clean["ad_group"]
    google_clean["creative_format"] = google_clean["campaign_type"]

    audit = {
        "meta": {
            "raw_rows": int(len(meta_raw)),
            "duplicate_rows": int(meta_dup_mask.sum()),
            "clean_rows": int(len(meta_clean)),
            "duplicate_dates": meta_dup_dates,
            "missing_dates": meta_missing,
            "duplicate_spend_inflated_usd": float(meta_raw.loc[meta_dup_mask, "Amount spent (USD)"].sum()),
            "duplicate_conv_value_inflated_usd": float(meta_raw.loc[meta_dup_mask, "Leads conversion value"].sum()),
        },
        "google": {
            "raw_rows": int(len(google_raw)),
            "duplicate_rows": int(google_dup_mask.sum()),
            "clean_rows": int(len(google_clean)),
            "duplicate_dates": google_dup_dates,
            "missing_dates": google_missing,
            "duplicate_spend_inflated_usd": float(google_raw.loc[google_dup_mask, "Cost"].sum()),
            "duplicate_conv_value_inflated_usd": float(google_raw.loc[google_dup_mask, "Conv. value"].sum()),
        },
        "date_start": full_range.min().strftime("%Y-%m-%d"),
        "date_end": full_range.max().strftime("%Y-%m-%d"),
        "calendar_days": int(len(full_range)),
    }
    return meta_clean, google_clean, audit


def add_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived paid-media efficiency KPIs from aggregated volume columns.

    Guards against zero denominators (returning 0.0 for rates/ROAS and NaN for
    cost/value ratios when clicks or conversions are zero).

    Args:
        df: DataFrame containing `impressions`, `clicks`, `spend`, `conversions`,
            and `conv_value`.

    Returns:
        Copy of `df` with `ctr_pct`, `cpc`, `cvr_pct`, `cpa`, `roas`, and
        `value_per_conv` columns added.
    """
    out = df.copy()
    out["ctr_pct"] = np.where(out["impressions"] > 0, (out["clicks"] / out["impressions"]) * 100.0, 0.0)
    out["cpc"] = np.where(out["clicks"] > 0, out["spend"] / out["clicks"], np.nan)
    out["cvr_pct"] = np.where(out["clicks"] > 0, (out["conversions"] / out["clicks"]) * 100.0, 0.0)
    out["cpa"] = np.where(out["conversions"] > 0, out["spend"] / out["conversions"], np.nan)
    out["roas"] = np.where(out["spend"] > 0, out["conv_value"] / out["spend"], 0.0)
    out["value_per_conv"] = np.where(out["conversions"] > 0, out["conv_value"] / out["conversions"], np.nan)
    return out


def agg_metrics(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Sum core delivery/conversion metrics by `group_cols` and attach derived KPIs.

    Args:
        df: Standardized ad performance DataFrame.
        group_cols: Dimension columns to group by (e.g., `["platform", "campaign"]`).

    Returns:
        Aggregated DataFrame with volume totals and derived KPI columns.
    """
    grouped = (
        df.groupby(group_cols, dropna=False)[["impressions", "clicks", "spend", "conversions", "conv_value"]]
        .sum()
        .reset_index()
    )
    return add_kpis(grouped)


def run_qualitative_tests(meta: pd.DataFrame, google: pd.DataFrame) -> dict[str, Any]:
    """Run statistical hypothesis tests on key qualitative patterns across both channels.

    Tests four questions:
    1. Meta Lead Form vs. High-Intent campaigns (lead quality & ROAS vs. cheap CPA).
    2. Meta creative formats (Video vs. Static vs. Carousel CTR, CVR, and ROAS).
    3. Google campaign intent (Brand vs. Category vs. Competitors vs. YouTube ROAS/CVR).
    4. Temporal shift between Q4 2024 and Spring 2025.

    Args:
        meta: Deduplicated Meta Ads DataFrame.
        google: Deduplicated Google Ads DataFrame.

    Returns:
        Nested dictionary of summary metrics and test statistics (`z`, `t`, `U`, `p`).
    """
    tests: dict[str, Any] = {}

    # 1. Meta Lead Form vs High-Intent Campaigns (Retargeting & LAL Demo Requests)
    lead_form = meta[meta["campaign"] == "Lead form | AP automation guide"]
    retargeting = meta[meta["campaign"] == "Retargeting | Site visitors 30d"]
    lal_demo = meta[meta["campaign"] == "Prospecting | Lookalike 1% demo requests"]
    high_intent = meta[
        meta["campaign"].isin(
            ["Retargeting | Site visitors 30d", "Prospecting | Lookalike 1% demo requests"]
        )
    ]

    lf_days = lead_form[lead_form["conversions"] > 0].copy()
    lf_days["vpl"] = lf_days["conv_value"] / lf_days["conversions"]
    hi_days = high_intent[high_intent["conversions"] > 0].copy()
    hi_days["vpl"] = hi_days["conv_value"] / hi_days["conversions"]

    lf_daily_roas = lead_form.groupby("date")[["spend", "conv_value"]].sum()
    lf_daily_roas = lf_daily_roas["conv_value"] / lf_daily_roas["spend"]
    hi_daily_roas = high_intent.groupby("date")[["spend", "conv_value"]].sum()
    hi_daily_roas = hi_daily_roas["conv_value"] / hi_daily_roas["spend"]

    tests["meta_lead_form_vs_high_intent"] = {
        "lead_form_cpa": float(lead_form["spend"].sum() / lead_form["conversions"].sum()),
        "high_intent_cpa": float(high_intent["spend"].sum() / high_intent["conversions"].sum()),
        "lead_form_value_per_lead": float(lead_form["conv_value"].sum() / lead_form["conversions"].sum()),
        "high_intent_value_per_lead": float(high_intent["conv_value"].sum() / high_intent["conversions"].sum()),
        "lead_form_roas": float(lead_form["conv_value"].sum() / lead_form["spend"].sum()),
        "high_intent_roas": float(high_intent["conv_value"].sum() / high_intent["spend"].sum()),
        "value_per_lead_test": welch_and_mannwhitney(hi_days["vpl"], lf_days["vpl"]),
        "daily_roas_test": welch_and_mannwhitney(hi_daily_roas, lf_daily_roas),
        "cvr_z_test": two_proportion_z_test(
            lead_form["conversions"].sum(),
            lead_form["clicks"].sum(),
            high_intent["conversions"].sum(),
            high_intent["clicks"].sum(),
        ),
        "retargeting_roas": float(retargeting["conv_value"].sum() / retargeting["spend"].sum()),
        "lal_demo_roas": float(lal_demo["conv_value"].sum() / lal_demo["spend"].sum()),
    }

    # 2. Meta Creative Format Comparison (excluding Lead Magnet): Video vs Static vs Carousel vs Social Proof
    meta_non_guide = meta[meta["creative_format"] != "Lead Magnet (Guide)"].copy()
    fmt_summary = agg_metrics(meta_non_guide, ["creative_format"]).set_index("creative_format")
    video_df = meta_non_guide[meta_non_guide["creative_format"] == "Video"]
    static_df = meta_non_guide[meta_non_guide["creative_format"] == "Static"]
    carousel_df = meta_non_guide[meta_non_guide["creative_format"] == "Carousel"]

    vid_roas = video_df.groupby("date")[["spend", "conv_value"]].sum()
    vid_roas = vid_roas["conv_value"] / vid_roas["spend"]
    stat_roas = static_df.groupby("date")[["spend", "conv_value"]].sum()
    stat_roas = stat_roas["conv_value"] / stat_roas["spend"]

    tests["meta_creative_formats"] = {
        "summary": fmt_summary.round(4).to_dict(orient="index"),
        "video_vs_static_ctr_z_test": two_proportion_z_test(
            video_df["clicks"].sum(),
            video_df["impressions"].sum(),
            static_df["clicks"].sum(),
            static_df["impressions"].sum(),
        ),
        "video_vs_static_cvr_z_test": two_proportion_z_test(
            video_df["conversions"].sum(),
            video_df["clicks"].sum(),
            static_df["conversions"].sum(),
            static_df["clicks"].sum(),
        ),
        "video_vs_static_roas_test": welch_and_mannwhitney(vid_roas, stat_roas),
        "video_vs_carousel_ctr_z_test": two_proportion_z_test(
            video_df["clicks"].sum(),
            video_df["impressions"].sum(),
            carousel_df["clicks"].sum(),
            carousel_df["impressions"].sum(),
        ),
    }

    # 3. Google Ads: Brand Search vs Non-Brand Search vs YouTube Video
    g_brand = google[google["campaign"] == "Search | Brand | US"]
    g_cat = google[google["campaign"] == "Search | Category | AP automation"]
    g_comp = google[google["campaign"] == "Search | Competitors | US"]
    g_yt = google[google["campaign"] == "YouTube | Product demo | Finance leaders"]

    g_brand_roas = g_brand.groupby("date")[["spend", "conv_value"]].sum()
    g_brand_roas = g_brand_roas["conv_value"] / g_brand_roas["spend"]
    g_cat_roas = g_cat.groupby("date")[["spend", "conv_value"]].sum()
    g_cat_roas = g_cat_roas["conv_value"] / g_cat_roas["spend"]
    g_yt_roas = g_yt.groupby("date")[["spend", "conv_value"]].sum()
    g_yt_roas = g_yt_roas["conv_value"] / g_yt_roas["spend"]

    tests["google_campaign_intent"] = {
        "brand_vs_category_cvr_z_test": two_proportion_z_test(
            g_brand["conversions"].sum(),
            g_brand["clicks"].sum(),
            g_cat["conversions"].sum(),
            g_cat["clicks"].sum(),
        ),
        "brand_vs_category_roas_test": welch_and_mannwhitney(g_brand_roas, g_cat_roas),
        "category_vs_competitors_roas_test": welch_and_mannwhitney(
            g_cat_roas,
            (g_comp.groupby("date")[["spend", "conv_value"]].sum().eval("conv_value / spend")),
        ),
        "category_vs_youtube_roas_test": welch_and_mannwhitney(g_cat_roas, g_yt_roas),
    }

    # 4. Early Period (Q4 2024: Oct-Dec) vs Late Period (Spring 2025: Mar-Jun) Shift
    combined = pd.concat([meta, google], ignore_index=True)
    early = combined[combined["date"] < "2025-01-01"]
    late = combined[combined["date"] >= "2025-03-01"]

    early_daily = early.groupby(["date", "platform"])[["spend", "conversions", "conv_value"]].sum().reset_index()
    late_daily = late.groupby(["date", "platform"])[["spend", "conversions", "conv_value"]].sum().reset_index()

    early_meta = early_daily[early_daily["platform"] == "Meta Ads"]
    late_meta = late_daily[late_daily["platform"] == "Meta Ads"]
    early_google = early_daily[early_daily["platform"] == "Google Ads"]
    late_google = late_daily[late_daily["platform"] == "Google Ads"]

    tests["temporal_shift_q4_vs_spring"] = {
        "meta_early_roas": float(early_meta["conv_value"].sum() / early_meta["spend"].sum()),
        "meta_late_roas": float(late_meta["conv_value"].sum() / late_meta["spend"].sum()),
        "meta_early_cpa": float(early_meta["spend"].sum() / early_meta["conversions"].sum()),
        "meta_late_cpa": float(late_meta["spend"].sum() / late_meta["conversions"].sum()),
        "meta_roas_test": welch_and_mannwhitney(
            late_meta["conv_value"] / late_meta["spend"],
            early_meta["conv_value"] / early_meta["spend"],
        ),
        "google_early_roas": float(early_google["conv_value"].sum() / early_google["spend"].sum()),
        "google_late_roas": float(late_google["conv_value"].sum() / late_google["spend"].sum()),
        "google_early_cpa": float(early_google["spend"].sum() / early_google["conversions"].sum()),
        "google_late_cpa": float(late_google["spend"].sum() / late_google["conversions"].sum()),
        "google_roas_test": welch_and_mannwhitney(
            late_google["conv_value"] / late_google["spend"],
            early_google["conv_value"] / early_google["spend"],
        ),
    }

    return tests


def plot_executive_trends(combined: pd.DataFrame) -> None:
    """Generate a 2x2 executive trend dashboard replacing the single Rolling CPA chart.

    Compares monthly Spend vs. Conversion Value, monthly ROAS, cleaned rolling
    28-day CPA (Cobaltdesk's original metric), and rolling 28-day ROAS.

    Args:
        combined: Concatenated, deduplicated Meta + Google daily DataFrame.
    """
    df = combined.copy()
    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()
    monthly = agg_metrics(df, ["month", "platform"])

    daily = agg_metrics(df, ["date", "platform"]).sort_values("date")
    rolling_rows = []
    for plat, grp in daily.groupby("platform"):
        # Resample to a continuous daily index so missing dates don't shrink the 28-day window.
        g = grp.set_index("date").resample("D").sum(numeric_only=True)
        r_spend = g["spend"].rolling(28, min_periods=28).sum()
        r_conv = g["conversions"].rolling(28, min_periods=28).sum()
        r_val = g["conv_value"].rolling(28, min_periods=28).sum()
        tmp = pd.DataFrame(
            {
                "date": g.index,
                "platform": plat,
                "rolling_cpa": r_spend / r_conv,
                "rolling_roas": r_val / r_spend,
            }
        ).dropna()
        rolling_rows.append(tmp)
    rolling = pd.concat(rolling_rows, ignore_index=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))
    fig.suptitle(
        "Cobaltdesk Paid Media Executive Report (Oct 2024 – Jun 2025, Deduplicated)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Monthly Spend vs Conversion Value
    ax = axes[0, 0]
    for plat, color in [("Meta Ads", META_COLOR), ("Google Ads", GOOGLE_COLOR)]:
        sub = monthly[monthly["platform"] == plat]
        ax.plot(sub["month"], sub["spend"], marker="o", linestyle="--", color=color, alpha=0.65, label=f"{plat} Spend")
        ax.plot(sub["month"], sub["conv_value"], marker="s", linewidth=2.2, color=color, label=f"{plat} Conv. Value")
    ax.set_title("Monthly Ad Spend (dashed) vs. Conversion Value (solid)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(fontsize=8, ncol=2)

    # Panel 2: Monthly ROAS
    ax = axes[0, 1]
    for plat, color in [("Meta Ads", META_COLOR), ("Google Ads", GOOGLE_COLOR)]:
        sub = monthly[monthly["platform"] == plat]
        ax.plot(sub["month"], sub["roas"], marker="o", linewidth=2.4, color=color, label=plat)
    ax.axhline(1.0, color="#CF222E", linestyle=":", linewidth=1.2, label="1.0x Break-even")
    ax.set_title("Monthly Return on Ad Spend (ROAS)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}x"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(fontsize=8)

    # Panel 3: Rolling 4-week CPA (their original metric, cleaned)
    ax = axes[1, 0]
    for plat, color in [("Meta Ads", META_COLOR), ("Google Ads", GOOGLE_COLOR)]:
        sub = rolling[rolling["platform"] == plat]
        ax.plot(sub["date"], sub["rolling_cpa"], linewidth=2.0, color=color, label=plat)
    ax.set_title("Rolling 28-Day CPA (Original Chart Metric, Cleaned)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(fontsize=8)

    # Panel 4: Rolling 4-week ROAS (what the original chart hid)
    ax = axes[1, 1]
    for plat, color in [("Meta Ads", META_COLOR), ("Google Ads", GOOGLE_COLOR)]:
        sub = rolling[rolling["platform"] == plat]
        ax.plot(sub["date"], sub["rolling_roas"], linewidth=2.0, color=color, label=plat)
    ax.axhline(1.0, color="#CF222E", linestyle=":", linewidth=1.2, label="1.0x Break-even")
    ax.set_title("Rolling 28-Day ROAS (Value / Spend)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}x"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax.legend(fontsize=8)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(CHARTS_DIR / "01_executive_platform_trends.png", dpi=180)
    plt.close(fig)


def plot_cpa_vs_roas_matrix(combined: pd.DataFrame) -> None:
    """Plot a campaign-level CPA vs. ROAS bubble chart (bubble size = total spend).

    Exposes the 'cheap CPA, low ROAS' trap (e.g., Meta Lead Form vs. Retargeting)
    using explicit label offsets so callout boxes do not overlap.

    Args:
        combined: Concatenated, deduplicated Meta + Google daily DataFrame.
    """
    camp = agg_metrics(combined, ["platform", "campaign"])

    label_offsets = {
        "Search | Brand | US": (18, -10),
        "Retargeting | Site visitors 30d": (18, 12),
        "Search | Competitors | US": (22, 16),
        "Search | Category | AP automation": (-65, -52),
        "Prospecting | Lookalike 1% demo requests": (18, 14),
        "Lead form | AP automation guide": (20, -24),
        "YouTube | Product demo | Finance leaders": (-45, 36),
        "Prospecting | Finance ops interests": (-175, 42),
    }

    fig, ax = plt.subplots(figsize=(13, 7.5))
    for _, row in camp.iterrows():
        color = META_COLOR if row["platform"] == "Meta Ads" else GOOGLE_COLOR
        size = max(row["spend"] / 35.0, 120)
        ax.scatter(
            row["cpa"],
            row["roas"],
            s=size,
            color=color,
            alpha=0.75,
            edgecolors="#24292F",
            linewidth=1.2,
        )
        label = row["campaign"].replace(" | ", "\n")
        dx, dy = label_offsets.get(row["campaign"], (12, 10))
        ax.annotate(
            f"{label}\n(${row['spend']:,.0f} spend | ${row['value_per_conv']:,.0f}/conv)",
            (row["cpa"], row["roas"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.2,
            arrowprops=dict(arrowstyle="-", color="#8C959F", lw=0.8),
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#D0D7DE", alpha=0.95),
        )

    ax.axhline(1.0, color="#CF222E", linestyle="--", linewidth=1.2, label="1.0x Break-even ROAS")
    ax.set_title("Campaign Efficiency Matrix: CPA vs. ROAS (Bubble Size = Total Spend)")
    ax.set_xlabel("Cost Per Acquisition / Lead (USD) — Lower is Cheaper")
    ax.set_ylabel("Return on Ad Spend (ROAS) — Higher is Better")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}x"))
    ax.set_xlim(left=0, right=camp["cpa"].max() * 1.32)
    ax.set_ylim(bottom=0, top=camp["roas"].max() * 1.18)

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=META_COLOR, markersize=10, label="Meta Ads"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=GOOGLE_COLOR, markersize=10, label="Google Ads"),
        plt.Line2D([0], [0], color="#CF222E", linestyle="--", label="1.0x Break-even"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=9)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "02_cpa_vs_roas_efficiency_matrix.png", dpi=180)
    plt.close(fig)


def plot_meta_creative_formats(meta: pd.DataFrame) -> None:
    """Plot Meta Ads ROAS by qualitative creative format and by individual ad creative.

    Highlights high-performing formats (>= 2.0x ROAS in green) vs. the low-value
    lead magnet format (amber) and underperforming prospecting creatives.

    Args:
        meta: Deduplicated Meta Ads DataFrame.
    """
    fmt = agg_metrics(meta, ["creative_format"]).sort_values("roas", ascending=True)
    ads = agg_metrics(meta, ["creative", "creative_format"]).sort_values("roas", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(
        "Meta Ads Qualitative Creative Breakdown: Format & Ad-Level Performance",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Left: Creative Format ROAS & Value/Lead
    ax = axes[0]
    bars = ax.barh(fmt["creative_format"], fmt["roas"], color=META_COLOR, alpha=0.85)
    ax.axvline(1.0, color="#CF222E", linestyle="--", linewidth=1.1)
    ax.set_title("ROAS by Creative Format (with Value/Lead & Spend)")
    ax.set_xlabel("ROAS (Conv. Value / Spend)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}x"))
    ax.set_xlim(0, fmt["roas"].max() * 1.42)
    for bar, (_, r) in zip(bars, fmt.iterrows()):
        ax.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{r['roas']:.2f}x  (${r['value_per_conv']:,.0f}/lead, ${r['spend']:,.0f})",
            va="center",
            fontsize=8.5,
        )

    # Right: Ad-level ROAS
    ax = axes[1]
    colors = [
        ACCENT_AMBER if "Lead Magnet" in f else (ACCENT_GREEN if r >= 2.0 else META_COLOR)
        for f, r in zip(ads["creative_format"], ads["roas"])
    ]
    bars2 = ax.barh(ads["creative"], ads["roas"], color=colors, alpha=0.88)
    ax.axvline(1.0, color="#CF222E", linestyle="--", linewidth=1.1)
    ax.set_title("ROAS by Individual Ad Creative")
    ax.set_xlabel("ROAS (Conv. Value / Spend)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}x"))
    ax.set_xlim(0, ads["roas"].max() * 1.38)
    for bar, (_, r) in zip(bars2, ads.iterrows()):
        ax.text(
            bar.get_width() + 0.05,
            bar.get_y() + bar.get_height() / 2,
            f"{r['roas']:.2f}x  (CPA ${r['cpa']:,.0f})",
            va="center",
            fontsize=8.3,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS_DIR / "03_meta_creative_format_performance.png", dpi=180)
    plt.close(fig)


def plot_google_campaigns(google: pd.DataFrame) -> None:
    """Plot Google Ads ROAS by ad group and Spend vs. Conversion Value by campaign.

    Color-codes ad groups by campaign intent (Brand, Category, Competitors,
    and YouTube Video) to contrast high-intent Search against upper-funnel Video.

    Args:
        google: Deduplicated Google Ads DataFrame.
    """
    ag = agg_metrics(google, ["campaign", "ad_group"]).sort_values("roas", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    fig.suptitle(
        "Google Ads Intent Breakdown: Brand vs. Category vs. Competitors vs. YouTube",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Left: ROAS by Ad Group
    ax = axes[0]
    color_map = {
        "Search | Brand | US": ACCENT_GREEN,
        "Search | Category | AP automation": GOOGLE_COLOR,
        "Search | Competitors | US": ACCENT_AMBER,
        "YouTube | Product demo | Finance leaders": ACCENT_SLATE,
    }
    bar_colors = [color_map.get(c, GOOGLE_COLOR) for c in ag["campaign"]]
    bars = ax.barh(ag["ad_group"], ag["roas"], color=bar_colors, alpha=0.88)
    ax.axvline(1.0, color="#CF222E", linestyle="--", linewidth=1.1)
    ax.set_title("ROAS by Google Ad Group")
    ax.set_xlabel("ROAS (Conv. Value / Cost)")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.1f}x"))
    ax.set_xlim(0, ag["roas"].max() * 1.35)
    for bar, (_, r) in zip(bars, ag.iterrows()):
        ax.text(
            bar.get_width() + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{r['roas']:.2f}x  (CPA ${r['cpa']:,.0f})",
            va="center",
            fontsize=8.3,
        )

    # Right: Spend vs Conversion Value by Campaign
    camp = agg_metrics(google, ["campaign"]).sort_values("spend", ascending=True)
    ax = axes[1]
    y = np.arange(len(camp))
    h = 0.36
    ax.barh(y - h / 2, camp["spend"], height=h, color="#D0D7DE", edgecolor="#57606A", label="Cost (Spend)")
    ax.barh(y + h / 2, camp["conv_value"], height=h, color=GOOGLE_COLOR, alpha=0.85, label="Conversion Value")
    ax.set_yticks(y)
    ax.set_yticklabels(camp["campaign"])
    ax.set_title("Google Spend vs. Conversion Value by Campaign")
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS_DIR / "04_google_campaign_type_breakdown.png", dpi=180)
    plt.close(fig)


def plot_data_quality_audit(meta_raw_path: Path, google_raw_path: Path, meta_clean: pd.DataFrame, google_clean: pd.DataFrame) -> None:
    """Overlay raw vs. deduplicated daily spend to visualize export anomalies.

    Highlights the 2x duplicate-row spike on Feb 3–6, 2025 and documents the
    missing calendar days (Oct 24 and Dec 17–19, 2024).

    Args:
        meta_raw_path: Path to the raw Meta Ads CSV export.
        google_raw_path: Path to the raw Google Ads CSV export.
        meta_clean: Deduplicated Meta Ads DataFrame.
        google_clean: Deduplicated Google Ads DataFrame.
    """
    m_raw = pd.read_csv(meta_raw_path)
    m_raw["date"] = pd.to_datetime(m_raw["Reporting starts"])
    g_raw = pd.read_csv(google_raw_path)
    g_raw["date"] = pd.to_datetime(g_raw["Day"])

    m_raw_daily = m_raw.groupby("date")["Amount spent (USD)"].sum()
    m_clean_daily = meta_clean.groupby("date")["spend"].sum()
    g_raw_daily = g_raw.groupby("date")["Cost"].sum()
    g_clean_daily = google_clean.groupby("date")["spend"].sum()

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    fig.suptitle(
        "Data Quality Audit: Raw Export Anomalies (Duplicate Feb 3–6 Rows & Missing Days)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    axes[0].plot(m_raw_daily.index, m_raw_daily.values, color="#CF222E", linestyle="--", alpha=0.85, linewidth=1.8, label="Raw Meta Spend (2x Spike Feb 3–6)")
    axes[0].plot(m_clean_daily.index, m_clean_daily.values, color=META_COLOR, linewidth=1.6, label="Deduplicated Meta Spend")
    axes[0].set_title("Meta Ads Daily Spend: Raw vs. Cleaned (Missing Dec 17–19, 2024)")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[0].legend(fontsize=9)

    axes[1].plot(g_raw_daily.index, g_raw_daily.values, color="#CF222E", linestyle="--", alpha=0.85, linewidth=1.8, label="Raw Google Cost (2x Spike Feb 3–6)")
    axes[1].plot(g_clean_daily.index, g_clean_daily.values, color="#0969DA", linewidth=1.6, label="Deduplicated Google Cost")
    axes[1].set_title("Google Ads Daily Cost: Raw vs. Cleaned (Missing Oct 24 & Dec 17–19, 2024)")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[1].legend(fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(CHARTS_DIR / "05_data_quality_audit.png", dpi=180)
    plt.close(fig)


def main() -> None:
    """Execute the full Cobaltdesk ad reporting pipeline end-to-end.

    Loads and audits raw CSVs, computes platform/campaign/creative summaries,
    runs qualitative statistical significance tests, saves all 5 charts and
    `summary_metrics.json`, and prints formatted tables to stdout.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    meta, google, audit = load_and_audit()
    combined = pd.concat(
        [
            meta[["date", "platform", "campaign", "ad_group", "creative", "creative_format", "impressions", "clicks", "spend", "conversions", "conv_value"]],
            google[["date", "platform", "campaign", "ad_group", "creative", "creative_format", "impressions", "clicks", "spend", "conversions", "conv_value"]],
        ],
        ignore_index=True,
    )

    platform_summary = agg_metrics(combined, ["platform"])
    overall_summary = add_kpis(
        pd.DataFrame([combined[["impressions", "clicks", "spend", "conversions", "conv_value"]].sum()])
    )
    overall_summary.insert(0, "platform", "Blended Total")

    campaign_summary = agg_metrics(combined, ["platform", "campaign"]).sort_values(["platform", "roas"], ascending=[True, False])
    meta_creative_summary = agg_metrics(meta, ["creative_format"]).sort_values("roas", ascending=False)
    meta_ad_summary = agg_metrics(meta, ["creative", "creative_format"]).sort_values("roas", ascending=False)
    google_adgroup_summary = agg_metrics(google, ["campaign", "ad_group"]).sort_values("roas", ascending=False)

    qualitative_tests = run_qualitative_tests(meta, google)

    plot_executive_trends(combined)
    plot_cpa_vs_roas_matrix(combined)
    plot_meta_creative_formats(meta)
    plot_google_campaigns(google)
    plot_data_quality_audit(DATA_DIR / "meta_ads.csv", DATA_DIR / "google_ads.csv", meta, google)

    summary_payload = {
        "audit": audit,
        "overall": overall_summary.round(4).to_dict(orient="records")[0],
        "by_platform": platform_summary.round(4).to_dict(orient="records"),
        "by_campaign": campaign_summary.round(4).to_dict(orient="records"),
        "meta_by_creative_format": meta_creative_summary.round(4).to_dict(orient="records"),
        "meta_by_ad": meta_ad_summary.round(4).to_dict(orient="records"),
        "google_by_ad_group": google_adgroup_summary.round(4).to_dict(orient="records"),
        "qualitative_tests": qualitative_tests,
    }
    with open(OUTPUT_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("=== DATA AUDIT ===")
    print(json.dumps(audit, indent=2))
    print("\n=== PLATFORM SUMMARY ===")
    print(pd.concat([platform_summary, overall_summary], ignore_index=True).to_string(index=False))
    print("\n=== CAMPAIGN SUMMARY ===")
    print(campaign_summary.to_string(index=False))
    print("\n=== META CREATIVE FORMAT SUMMARY ===")
    print(meta_creative_summary.to_string(index=False))
    print("\n=== QUALITATIVE SIGNIFICANCE TESTS ===")
    print(json.dumps(qualitative_tests, indent=2))


if __name__ == "__main__":
    main()
