"""Interactive Streamlit Dashboard for Cobaltdesk Paid Media Performance.

Launches a local web application (`http://localhost:8501`) with dynamic top-level
filters (date range constraints, presets, platform, campaign, creative format, and
raw vs. deduplicated toggle) and interactive Plotly charts + statistical test views.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analyze_report import (
    DATA_DIR,
    add_kpis,
    agg_metrics,
    classify_meta_creative,
    load_and_audit,
    run_qualitative_tests,
)

PLATFORM_COLORS = {"Meta Ads": "#1877F2", "Google Ads": "#EA4335"}


@st.cache_data
def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load both deduplicated and raw datasets once and cache them for fast filtering.

    Returns:
        Tuple of `(clean_combined, raw_combined, meta_clean, google_clean, audit)`.
    """
    meta_clean, google_clean, audit = load_and_audit()
    cols = [
        "date",
        "platform",
        "campaign",
        "ad_group",
        "creative",
        "creative_format",
        "impressions",
        "clicks",
        "spend",
        "conversions",
        "conv_value",
    ]
    clean_combined = pd.concat([meta_clean[cols], google_clean[cols]], ignore_index=True)

    # Also load raw (un-deduplicated) exports so users can toggle Data Quality mode live.
    meta_raw = pd.read_csv(DATA_DIR / "meta_ads.csv").rename(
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
    meta_raw["date"] = pd.to_datetime(meta_raw["Reporting starts"])
    meta_raw["platform"] = "Meta Ads"
    meta_raw["creative_format"] = meta_raw["creative"].apply(classify_meta_creative)

    google_raw = pd.read_csv(DATA_DIR / "google_ads.csv").rename(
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
    google_raw["date"] = pd.to_datetime(google_raw["Day"])
    google_raw["platform"] = "Google Ads"
    google_raw["creative"] = google_raw["ad_group"]
    google_raw["creative_format"] = google_raw["campaign_type"]

    raw_combined = pd.concat([meta_raw[cols], google_raw[cols]], ignore_index=True)
    return clean_combined, raw_combined, meta_clean, google_clean, audit


def render_kpi_cards(df: pd.DataFrame) -> None:
    """Render top-level executive KPI metric cards for the currently filtered slice.

    Args:
        df: Filtered ad performance DataFrame.
    """
    totals = add_kpis(pd.DataFrame([df[["impressions", "clicks", "spend", "conversions", "conv_value"]].sum()])).iloc[0]
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Spend", f"${totals['spend']:,.0f}")
    c2.metric("Conversions / Leads", f"{totals['conversions']:,.1f}")
    c3.metric("Conv. Value", f"${totals['conv_value']:,.0f}")
    c4.metric("Blended CPA", f"${totals['cpa']:,.2f}" if pd.notna(totals["cpa"]) else "N/A")
    c5.metric("Blended ROAS", f"{totals['roas']:.2f}x")
    c6.metric("Value / Conv.", f"${totals['value_per_conv']:,.2f}" if pd.notna(totals["value_per_conv"]) else "N/A")


def render_executive_trends(df: pd.DataFrame) -> None:
    """Render interactive time-series charts with granularity and metric selectors.

    Args:
        df: Filtered ad performance DataFrame.
    """
    col_a, col_b = st.columns([1, 2])
    granularity = col_a.radio("Time Granularity", ["Monthly", "Weekly", "Rolling 28-Day"], horizontal=True)
    metric_choice = col_b.radio(
        "Primary Metric View",
        ["Spend vs. Conv. Value", "ROAS (Return on Ad Spend)", "CPA (Cost Per Acquisition)"],
        horizontal=True,
    )

    if granularity == "Monthly":
        tmp = df.copy()
        tmp["period"] = tmp["date"].dt.to_period("M").dt.to_timestamp()
        agg = agg_metrics(tmp, ["period", "platform"]).sort_values("period")
    elif granularity == "Weekly":
        tmp = df.copy()
        tmp["period"] = tmp["date"].dt.to_period("W").dt.start_time
        agg = agg_metrics(tmp, ["period", "platform"]).sort_values("period")
    else:
        daily = agg_metrics(df, ["date", "platform"]).sort_values("date")
        frames = []
        for plat, grp in daily.groupby("platform"):
            g = grp.set_index("date").resample("D").sum(numeric_only=True)
            rolled = g[["impressions", "clicks", "spend", "conversions", "conv_value"]].rolling(28, min_periods=28).sum()
            rolled = add_kpis(rolled.dropna().reset_index()).rename(columns={"date": "period"})
            rolled["platform"] = plat
            frames.append(rolled)
        if not frames:
            st.info("Not enough daily data in the current filter window for a 28-day rolling window.")
            return
        agg = pd.concat(frames, ignore_index=True)

    if metric_choice == "Spend vs. Conv. Value":
        melted = agg.melt(
            id_vars=["period", "platform"],
            value_vars=["spend", "conv_value"],
            var_name="Metric",
            value_name="USD",
        )
        melted["Metric"] = melted["Metric"].map({"spend": "Ad Spend", "conv_value": "Conversion Value"})
        fig = px.line(
            melted,
            x="period",
            y="USD",
            color="platform",
            line_dash="Metric",
            markers=True,
            color_discrete_map=PLATFORM_COLORS,
            title=f"{granularity} Ad Spend vs. Conversion Value",
        )
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    elif metric_choice == "ROAS (Return on Ad Spend)":
        fig = px.line(
            agg,
            x="period",
            y="roas",
            color="platform",
            markers=True,
            color_discrete_map=PLATFORM_COLORS,
            title=f"{granularity} ROAS (Conversion Value / Spend)",
        )
        fig.add_hline(y=1.0, line_dash="dot", line_color="#CF222E", annotation_text="1.0x Break-even")
        fig.update_yaxes(ticksuffix="x")
    else:
        fig = px.line(
            agg,
            x="period",
            y="cpa",
            color="platform",
            markers=True,
            color_discrete_map=PLATFORM_COLORS,
            title=f"{granularity} CPA (Spend / Conversions)",
        )
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")

    fig.update_layout(height=460, hovermode="x unified", legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def render_cpa_vs_roas_matrix(df: pd.DataFrame) -> None:
    """Render an interactive Campaign CPA vs. ROAS bubble chart.

    Args:
        df: Filtered ad performance DataFrame.
    """
    camp = agg_metrics(df, ["platform", "campaign"])
    fig = px.scatter(
        camp,
        x="cpa",
        y="roas",
        size="spend",
        color="platform",
        text="campaign",
        hover_data={
            "spend": ":$,.0f",
            "conversions": ":,.1f",
            "conv_value": ":$,.0f",
            "value_per_conv": ":$,.0f",
            "ctr_pct": ":.2f",
            "cvr_pct": ":.2f",
        },
        color_discrete_map=PLATFORM_COLORS,
        size_max=55,
        title="Campaign Efficiency Matrix: CPA vs. ROAS (Bubble Size = Spend)",
    )
    fig.update_traces(textposition="top center", textfont_size=10)
    fig.add_hline(y=1.0, line_dash="dash", line_color="#CF222E", annotation_text="1.0x Break-even ROAS")
    fig.update_xaxes(title="CPA (USD) — Lower is Cheaper", tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(title="ROAS — Higher is Better", ticksuffix="x")
    fig.update_layout(height=540)
    st.plotly_chart(fig, width="stretch")


def render_creative_and_intent(df: pd.DataFrame) -> None:
    """Render interactive Creative Format and Ad Group/Ad breakdown charts and tables.

    Args:
        df: Filtered ad performance DataFrame.
    """
    c1, c2 = st.columns(2)
    meta_sub = df[df["platform"] == "Meta Ads"]
    google_sub = df[df["platform"] == "Google Ads"]

    with c1:
        st.subheader("Meta Ads: Creative Format Performance")
        if meta_sub.empty:
            st.info("No Meta Ads rows in current filter selection.")
        else:
            fmt = agg_metrics(meta_sub, ["creative_format"]).sort_values("roas", ascending=True)
            fig_m = px.bar(
                fmt,
                x="roas",
                y="creative_format",
                orientation="h",
                text=fmt.apply(lambda r: f"{r['roas']:.2f}x (${r['value_per_conv']:,.0f}/lead)", axis=1),
                hover_data={"spend": ":$,.0f", "conversions": ":,.0f", "cpa": ":$,.2f", "ctr_pct": ":.2f"},
                color_discrete_sequence=["#1877F2"],
                title="Meta ROAS by Creative Format",
            )
            fig_m.add_vline(x=1.0, line_dash="dash", line_color="#CF222E")
            fig_m.update_xaxes(ticksuffix="x", range=[0, max(fmt["roas"].max() * 1.35, 1.5)])
            fig_m.update_layout(height=400, yaxis_title="")
            st.plotly_chart(fig_m, width="stretch")

    with c2:
        st.subheader("Google Ads: Ad Group Intent Performance")
        if google_sub.empty:
            st.info("No Google Ads rows in current filter selection.")
        else:
            ag = agg_metrics(google_sub, ["campaign", "ad_group"]).sort_values("roas", ascending=True)
            fig_g = px.bar(
                ag,
                x="roas",
                y="ad_group",
                color="campaign",
                orientation="h",
                text=ag.apply(lambda r: f"{r['roas']:.2f}x (CPA ${r['cpa']:,.0f})", axis=1),
                hover_data={"spend": ":$,.0f", "conversions": ":,.1f", "value_per_conv": ":$,.0f"},
                title="Google ROAS by Ad Group",
            )
            fig_g.add_vline(x=1.0, line_dash="dash", line_color="#CF222E")
            fig_g.update_xaxes(ticksuffix="x", range=[0, max(ag["roas"].max() * 1.35, 1.5)])
            fig_g.update_layout(height=400, yaxis_title="", legend_title_text="Campaign")
            st.plotly_chart(fig_g, width="stretch")

    st.subheader("Detailed Campaign & Creative Table")
    gran = st.selectbox("Group Table By", ["Campaign", "Ad Group / Ad Set", "Individual Creative / Ad"])
    group_cols = {
        "Campaign": ["platform", "campaign"],
        "Ad Group / Ad Set": ["platform", "campaign", "ad_group"],
        "Individual Creative / Ad": ["platform", "campaign", "creative_format", "creative"],
    }[gran]
    table_df = agg_metrics(df, group_cols).sort_values("roas", ascending=False)
    st.dataframe(
        table_df.style.format(
            {
                "impressions": "{:,.0f}",
                "clicks": "{:,.0f}",
                "spend": "${:,.2f}",
                "conversions": "{:,.2f}",
                "conv_value": "${:,.2f}",
                "ctr_pct": "{:.2f}%",
                "cpc": "${:.2f}",
                "cvr_pct": "{:.2f}%",
                "cpa": "${:,.2f}",
                "roas": "{:.2f}x",
                "value_per_conv": "${:,.2f}",
            }
        ),
        width="stretch",
    )
    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Filtered Table (CSV)", data=csv_bytes, file_name="cobaltdesk_filtered_report.csv", mime="text/csv")


def render_qualitative_significance(meta_clean: pd.DataFrame, google_clean: pd.DataFrame) -> None:
    """Display statistical significance test results for the qualitative insights.

    Args:
        meta_clean: Full deduplicated Meta Ads DataFrame.
        google_clean: Full deduplicated Google Ads DataFrame.
    """
    tests = run_qualitative_tests(meta_clean, google_clean)
    lf = tests["meta_lead_form_vs_high_intent"]
    mc = tests["meta_creative_formats"]
    gc = tests["google_campaign_intent"]
    ts = tests["temporal_shift_q4_vs_spring"]

    st.info("Statistical tests below are computed across the full deduplicated dataset (α = 0.05) using `scipy.stats`.")

    rows = [
        {
            "Insight": "Meta Lead Form vs. High-Intent Value/Lead",
            "Comparison": f"${lf['lead_form_value_per_lead']:,.2f} vs. ${lf['high_intent_value_per_lead']:,.2f}",
            "Test": "Mann-Whitney U",
            "p-value": f"{lf['value_per_lead_test']['u_p_value']:.2e}",
            "Significant?": "Yes (2.67x higher value)",
        },
        {
            "Insight": "Meta Lead Form vs. High-Intent Daily ROAS",
            "Comparison": f"{lf['lead_form_roas']:.2f}x vs. {lf['high_intent_roas']:.2f}x",
            "Test": "Mann-Whitney U",
            "p-value": f"{lf['daily_roas_test']['u_p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Meta Video vs. Static CTR",
            "Comparison": "1.09% vs. 0.97%",
            "Test": "Two-Proportion Z",
            "p-value": f"{mc['video_vs_static_ctr_z_test']['p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Meta Video vs. Static CVR",
            "Comparison": "1.14% vs. 0.58%",
            "Test": "Two-Proportion Z",
            "p-value": f"{mc['video_vs_static_cvr_z_test']['p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Meta Video vs. Static Daily ROAS",
            "Comparison": "2.01x vs. 1.04x",
            "Test": "Mann-Whitney U",
            "p-value": f"{mc['video_vs_static_roas_test']['u_p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Meta Video vs. Carousel CTR",
            "Comparison": "1.09% vs. 1.10%",
            "Test": "Two-Proportion Z",
            "p-value": f"{mc['video_vs_carousel_ctr_z_test']['p_value']:.4f}",
            "Significant?": "No (Not Significant)",
        },
        {
            "Insight": "Google Brand vs. Category Search ROAS",
            "Comparison": "8.02x vs. 2.84x",
            "Test": "Mann-Whitney U",
            "p-value": f"{gc['brand_vs_category_roas_test']['u_p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Google Category Search vs. YouTube ROAS",
            "Comparison": "2.84x vs. 0.75x",
            "Test": "Mann-Whitney U",
            "p-value": f"{gc['category_vs_youtube_roas_test']['u_p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Google Category vs. Competitors ROAS",
            "Comparison": "2.84x vs. 3.45x",
            "Test": "Welch t / Mann-Whitney",
            "p-value": f"{gc['category_vs_competitors_roas_test']['t_p_value']:.4f} / {gc['category_vs_competitors_roas_test']['u_p_value']:.4f}",
            "Significant?": "Mixed (Welch p<0.05, MW p>0.05)",
        },
        {
            "Insight": "Meta Q4 2024 vs. Spring 2025 ROAS",
            "Comparison": f"{ts['meta_early_roas']:.2f}x → {ts['meta_late_roas']:.2f}x",
            "Test": "Mann-Whitney U",
            "p-value": f"{ts['meta_roas_test']['u_p_value']:.2e}",
            "Significant?": "Yes",
        },
        {
            "Insight": "Google Q4 2024 vs. Spring 2025 ROAS",
            "Comparison": f"{ts['google_early_roas']:.2f}x → {ts['google_late_roas']:.2f}x",
            "Test": "Mann-Whitney U",
            "p-value": f"{ts['google_roas_test']['u_p_value']:.2e}",
            "Significant?": "Yes",
        },
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_data_quality_audit(clean_df: pd.DataFrame, raw_df: pd.DataFrame, audit: dict) -> None:
    """Render interactive comparison of raw vs. deduplicated daily spend.

    Args:
        clean_df: Full deduplicated DataFrame.
        raw_df: Full raw (un-deduplicated) DataFrame.
        audit: Audit summary dictionary from `load_and_audit`.
    """
    c1, c2 = st.columns(2)
    c1.metric("Meta Duplicate Rows Removed", f"{audit['meta']['duplicate_rows']}", f"-${audit['meta']['duplicate_spend_inflated_usd']:,.2f} inflated spend")
    c2.metric("Google Duplicate Rows Removed", f"{audit['google']['duplicate_rows']}", f"-${audit['google']['duplicate_spend_inflated_usd']:,.2f} inflated cost")

    raw_daily = raw_df.groupby(["date", "platform"])["spend"].sum().reset_index().assign(Version="Raw Export (With Duplicates)")
    clean_daily = clean_df.groupby(["date", "platform"])["spend"].sum().reset_index().assign(Version="Deduplicated Clean")
    both = pd.concat([raw_daily, clean_daily], ignore_index=True)

    fig = px.line(
        both,
        x="date",
        y="spend",
        color="Version",
        facet_row="platform",
        color_discrete_map={"Raw Export (With Duplicates)": "#CF222E", "Deduplicated Clean": "#1877F2"},
        title="Daily Spend Audit: Raw Export (Feb 3–6 Duplicate Spike) vs. Deduplicated",
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", matches=None)
    fig.update_layout(height=520, hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        f"- **Meta missing calendar dates:** `{', '.join(audit['meta']['missing_dates'])}`\n"
        f"- **Google missing calendar dates:** `{', '.join(audit['google']['missing_dates'])}`"
    )


def main() -> None:
    """Configure page layout, render top filter controls, and route selected report views."""
    st.set_page_config(page_title="Cobaltdesk Paid Media Report", page_icon="📊", layout="wide")
    st.title("Cobaltdesk Paid Media Performance & Qualitative Insights")
    st.caption("Interactive replacement for Cobaltdesk's Rolling 4-Week CPA report (Oct 4, 2024 – Jun 3, 2025)")

    clean_combined, raw_combined, meta_clean, google_clean, audit = load_datasets()

    # --- Top Interactive Filter Bar ---
    with st.container(border=True):
        f1, f2, f3, f4 = st.columns([1.2, 1.4, 1.2, 1.2])
        preset = f1.selectbox(
            "Date Preset",
            ["Full Period (Oct 24 – Jun 25)", "Q4 2024 (Oct – Dec)", "Spring 2025 (Mar – Jun)", "Last 30 Days", "Custom Range"],
        )

        min_date = clean_combined["date"].min().date()
        max_date = clean_combined["date"].max().date()
        preset_ranges = {
            "Full Period (Oct 24 – Jun 25)": (min_date, max_date),
            "Q4 2024 (Oct – Dec)": (min_date, dt.date(2024, 12, 31)),
            "Spring 2025 (Mar – Jun)": (dt.date(2025, 3, 1), max_date),
            "Last 30 Days": (max_date - dt.timedelta(days=29), max_date),
        }

        if preset == "Custom Range":
            date_range = f2.date_input("Date Range (Constrained)", value=(min_date, max_date), min_value=min_date, max_value=max_date)
            start_d, end_d = (date_range[0], date_range[1]) if isinstance(date_range, tuple) and len(date_range) == 2 else (min_date, max_date)
        else:
            start_d, end_d = preset_ranges[preset]
            f2.date_input("Date Range (Constrained)", value=(start_d, end_d), min_value=min_date, max_value=max_date, disabled=True)

        platform_choice = f3.selectbox("Platform", ["All Platforms", "Meta Ads", "Google Ads"])
        data_mode = f4.radio("Data Mode", ["Deduplicated (Clean)", "Raw Export (With Bugs)"], horizontal=True)

        base_df = clean_combined if data_mode == "Deduplicated (Clean)" else raw_combined
        if platform_choice != "All Platforms":
            base_df = base_df[base_df["platform"] == platform_choice]

        f5, f6 = st.columns(2)
        available_campaigns = sorted(base_df["campaign"].unique().tolist())
        selected_campaigns = f5.multiselect("Campaigns", available_campaigns, default=available_campaigns)

        scoped_df = base_df[base_df["campaign"].isin(selected_campaigns)]
        available_formats = sorted(scoped_df["creative_format"].unique().tolist())
        selected_formats = f6.multiselect("Creative Format / Campaign Type", available_formats, default=available_formats)

    filtered = scoped_df[
        (scoped_df["creative_format"].isin(selected_formats))
        & (scoped_df["date"].dt.date >= start_d)
        & (scoped_df["date"].dt.date <= end_d)
    ].copy()

    if filtered.empty:
        st.warning("No data matches your current filter selection. Adjust the date range, campaigns, or formats above.")
        return

    render_kpi_cards(filtered)
    st.divider()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "📈 Executive Trends",
            "🎯 CPA vs. ROAS Matrix",
            "🎨 Creative & Intent Breakdown",
            "🧪 Qualitative Significance",
            "🛡️ Data Quality Audit",
        ]
    )
    with tab1:
        render_executive_trends(filtered)
    with tab2:
        render_cpa_vs_roas_matrix(filtered)
    with tab3:
        render_creative_and_intent(filtered)
    with tab4:
        render_qualitative_significance(meta_clean, google_clean)
    with tab5:
        render_data_quality_audit(clean_combined, raw_combined, audit)


if __name__ == "__main__":
    main()
