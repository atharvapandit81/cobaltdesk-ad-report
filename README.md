# Cobaltdesk Paid Media Performance & Qualitative Insights Report

A reproducible Python reporting pipeline and **interactive localhost dashboard** replacing Cobaltdesk's single-metric **Rolling 4-Week CPA** chart with a multi-dimensional, statistically validated paid media report across **Meta Ads** and **Google Ads** (`2024-10-04` to `2025-06-03`, 243 calendar days).

---

## Quick Start: Launch & View the Interactive Dashboard

You can explore the entire report interactively in your browser with date-range constraints, presets, platform/campaign/creative filters, a Raw vs. Deduplicated toggle, and downloadable tables:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard.py
```

Running `streamlit run dashboard.py` automatically prints a clickable **`http://localhost:8501`** link in your terminal and opens the dashboard with 5 interactive tabs:
- **Executive Trends** (Monthly, Weekly, and Rolling 28-Day Spend, Conv. Value, ROAS, and CPA)
- **CPA vs. ROAS Matrix** (interactive bubble chart exposing low-value leads)
- **Creative & Intent Breakdown** (Meta creative formats, Google ad groups, and CSV export)
- **Qualitative Significance** (`scipy.stats` hypothesis tests and p-values)
- **Data Quality Audit** (Raw vs. Deduplicated daily spend comparison)

*(Prefer static output? Run `python analyze_report.py` to generate all 5 PNG charts in `output/charts/` and `output/summary_metrics.json`.)*

---

## Qualitative Analysis & Key Findings Summary

Beyond aggregate spend and CPA, we ran `scipy.stats` hypothesis tests (`α = 0.05`) across qualitative dimensions (offer intent, creative format, search intent, and seasonality):

1. **Lead Magnet vs. High-Intent Offer Quality (`p = 5.78e-95`, Significant):** `Lead form | AP automation guide` looks cheap at `$135.64` CPA, but yields only **`$147.34`/lead** (`1.09x ROAS`). High-intent demo/retargeting campaigns yield **`$393.33`/lead** (`2.59x ROAS`, **2.67x higher value/lead**).
2. **Meta Creative Format Lift (`p = 1.76e-14`, Significant):** `Social Proof (Quote)` (`4.33x ROAS`) and `Video` (`2.01x ROAS`) significantly outperform `Static` (`1.04x ROAS`) on CTR (`p = 2.08e-47`), CVR (`p = 2.40e-12`), and daily ROAS (`p = 1.76e-14`). Notably, `Video` vs. `Carousel` CTR (`1.09%` vs. `1.10%`) is **not significant** (`p = 0.538`) — Video wins on downstream conversion efficiency, not clicks.
3. **Google Search Intent vs. YouTube Awareness (`p = 9.70e-21`, Significant):** `Search | Brand | US` (`8.02x ROAS`) and `Search | Category | AP automation` (`2.84x ROAS`) vastly outperform `YouTube | Product demo | Finance leaders` (`0.75x ROAS`). `Search | Competitors | US` drives the highest value/conversion (`$516.06`, `3.45x ROAS`).
4. **Q4 2024 → Spring 2025 Efficiency Gains (`p < 1e-6`, Significant):** Meta ROAS improved from `0.90x → 2.24x` (`p = 8.97e-14`) and Google ROAS improved from `2.04x → 4.14x` (`p = 1.53e-07`).

---

## Why Cobaltdesk's Current Report Is Misleading

Cobaltdesk's existing monthly report only plots **Rolling 4-week CPA** for Meta Ads vs. Google Ads. That single line hides three critical realities:

1. **Raw Export Data Quality Bugs:** Both CSVs contain **exact duplicate rows for Feb 3–6, 2025** (`40` duplicate Meta rows inflating spend by `$3,242.89` and conversion value by `$4,890.83`; `36` duplicate Google rows inflating spend by `$1,310.39` and conversion value by `$4,506.46`), plus missing dates (`2024-12-17` to `2024-12-19` on both platforms, and `2024-10-24` on Google Ads).
2. **The "Cheap CPA" Illusion:** Meta's `Lead form | AP automation guide` looks healthy on a CPA chart (`$135.64` CPA), **but each lead is worth only `$147.34`** (`1.09x ROAS`, barely breaking even). Meanwhile, `Retargeting | Site visitors 30d` (`$100.75` CPA, `$422.41` value/lead) delivers **4.19x ROAS**.
3. **Budget Misallocation Across Intent & Creative:** **71.6% of total spend (`$193,144.05`)** goes to Meta (`1.77x ROAS`), while **28.4% (`$76,524.81`)** goes to Google Ads (`3.70x ROAS`). Inside Meta, `Prospecting | Finance ops interests` burned **`$48,073.42` at `0.50x ROAS`** (`$677.09` CPA).

---

## 1. Executive Summary (Deduplicated Totals)

| Platform | Impressions | Clicks | Spend | Conversions / Leads | Conv. Value | CTR | CPC | CVR | CPA | ROAS | Value / Conv |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Google Ads** | 1,759,503 | 27,426 | \$76,524.81 | 667.81 | \$283,247.76 | 1.56% | \$2.79 | 2.43% | \$114.59 | **3.70x** | \$424.14 |
| **Meta Ads** | 8,480,922 | 93,837 | \$193,144.05 | 1,058.00 | \$341,179.88 | 1.11% | \$2.06 | 1.13% | \$182.56 | **1.77x** | \$322.48 |
| **Blended Total** | **10,240,425** | **121,263** | **\$269,668.86** | **1,725.81** | **\$624,427.64** | **1.18%** | **\$2.22** | **1.42%** | **\$156.26** | **2.32x** | **\$361.82** |

![Executive Platform Trends](output/charts/01_executive_platform_trends.png)

---

## 2. Campaign Efficiency Matrix (CPA vs. ROAS)

| Platform | Campaign | Spend | Conversions | Conv. Value | CTR | CVR | CPA | ROAS | Value / Conv |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Ads | `Search \| Brand \| US` | \$15,651.32 | 297.69 | \$125,497.84 | 11.06% | 3.63% | \$52.58 | **8.02x** | \$421.57 |
| Google Ads | `Search \| Competitors \| US` | \$21,987.53 | 146.98 | \$75,850.32 | 4.51% | 3.65% | \$149.60 | **3.45x** | \$516.06 |
| Google Ads | `Search \| Category \| AP automation` | \$25,255.26 | 189.36 | \$71,687.15 | 5.23% | 2.98% | \$133.37 | **2.84x** | \$378.58 |
| Google Ads | `YouTube \| Product demo \| Finance leaders` | \$13,630.70 | 33.78 | \$10,212.45 | 0.60% | 0.38% | \$403.51 | **0.75x** | \$302.32 |
| Meta Ads | `Retargeting \| Site visitors 30d` | \$37,377.09 | 371.00 | \$156,712.42 | 1.61% | 2.76% | \$100.75 | **4.19x** | \$422.41 |
| Meta Ads | `Prospecting \| Lookalike 1% demo requests` | \$68,628.94 | 328.00 | \$118,226.44 | 1.10% | 1.03% | \$209.23 | **1.72x** | \$360.45 |
| Meta Ads | `Lead form \| AP automation guide` | \$39,064.60 | 288.00 | \$42,432.63 | 1.20% | 1.27% | \$135.64 | **1.09x** | \$147.34 |
| Meta Ads | `Prospecting \| Finance ops interests` | \$48,073.42 | 71.00 | \$23,808.39 | 0.90% | 0.27% | \$677.09 | **0.50x** | \$335.33 |

![Campaign Efficiency Matrix](output/charts/02_cpa_vs_roas_efficiency_matrix.png)

---

## 3. Qualitative Data Insights & Statistical Significance

All hypothesis tests were run in `scipy.stats` on the deduplicated dataset (`α = 0.05`).

### Insight 1: Lead Magnet Forms Produce Low-Value Leads Despite Low CPA
- **Observation:** `Lead form | AP automation guide` has a lower CPA (`$135.64`) than high-intent demo/retargeting campaigns (`$151.65` combined across `Retargeting | Site visitors 30d` and `Prospecting | Lookalike 1% demo requests`), and even a higher click-to-lead CVR (`1.27%` vs `1.16%`, two-proportion z-test `z = -2.78`, `p = 0.0055`).
- **The Qualitative Catch:** High-intent leads are worth **`$393.33` per lead** vs. **`$147.34` per lead** for the guide form (**2.67x higher value/lead**) and yield **`2.59x` ROAS vs. `1.09x` ROAS**.
- **Significance:**
  - Value per lead (Mann-Whitney U): `U = 107,724.0`, **`p = 5.78e-95`** (Welch's t-test `t = 115.17`, `p < 1e-300`) — **Highly Significant**.
  - Daily ROAS (Mann-Whitney U): `U = 39,776.5`, **`p = 4.03e-13`** (Welch's t-test `t = 8.85`, `p = 4.79e-17`) — **Highly Significant**.

### Insight 2: Meta Creative Format & Messaging Performance
Classifying Meta creatives qualitatively by format (`Social Proof (Quote)`, `Video`, `Carousel`, `Lead Magnet (Guide)`, `Static`):

| Creative Format | Spend | Leads | CPA | CTR | CVR | Value / Lead | ROAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Social Proof (Quote)` | \$18,664.27 | 189 | \$98.75 | 1.61% | 2.81% | \$428.04 | **4.33x** |
| `Video` | \$74,204.38 | 387 | \$191.74 | 1.09% | 1.14% | \$385.15 | **2.01x** |
| `Carousel` | \$13,740.02 | 55 | \$249.82 | 1.10% | 0.86% | \$355.56 | **1.42x** |
| `Lead Magnet (Guide)` | \$39,064.60 | 288 | \$135.64 | 1.20% | 1.27% | \$147.34 | **1.09x** |
| `Static` | \$47,470.78 | 139 | \$341.52 | 0.97% | 0.58% | \$354.23 | **1.04x** |

- **Video vs. Static (Significance):**
  - CTR (`1.09%` vs `0.97%`): `z = 14.46`, **`p = 2.08e-47`** — **Highly Significant**.
  - CVR (`1.14%` vs `0.58%`): `z = 7.01`, **`p = 2.40e-12`** — **Highly Significant**.
  - Daily ROAS (`2.01x` vs `1.04x`): Mann-Whitney **`p = 1.76e-14`** (Welch's `t = 6.97`, `p = 1.12e-11`) — **Highly Significant**.
- **Video vs. Carousel CTR (Nuance — Not Significant):**
  - CTR (`1.09%` vs `1.10%`): `z = -0.62`, **`p = 0.538`** — **Not Significant**. Video's advantage over Carousel is downstream conversion efficiency (`2.01x` vs `1.42x` ROAS), not click-through rate.
- **Note on Context:** `Social Proof (Quote)` (`Customer quote – Halvorsen Group`) and `Demo walkthrough 45s` (`4.05x` ROAS) both run inside `Retargeting | Site visitors 30d`, so audience intent amplifies their creative lift. Conversely, inside cold prospecting (`Prospecting | Finance ops interests`), `Video – Demo walkthrough` (`0.38x` ROAS) and `Static – Stop chasing approvals` (`0.59x` ROAS) both underperform.

![Meta Creative Format Breakdown](output/charts/03_meta_creative_format_performance.png)

### Insight 3: Google Search Intent vs. YouTube Awareness
- **Brand vs. Category Search:** `Search | Brand | US` (`8.02x` ROAS, `3.63%` CVR) significantly outperforms `Search | Category | AP automation` (`2.84x` ROAS, `2.98%` CVR) on both CVR (`z = 2.15`, **`p = 0.0312`**) and daily ROAS (Mann-Whitney **`p = 1.52e-14`**).
- **Category Search vs. YouTube Video:** `Search | Category | AP automation` (`2.84x` ROAS) vastly outperforms `YouTube | Product demo | Finance leaders` (`0.75x` ROAS, `$403.51` CPA) on daily ROAS (Mann-Whitney **`p = 9.70e-21`**).
- **Category vs. Competitors Search (Nuance):** `Search | Competitors | US` yields the highest value per conversion across the entire account (**`$516.06`**) and `3.45x` ROAS vs. Category's `2.84x`. Welch's t-test on daily ROAS shows **`p = 0.0415`**, while the non-parametric Mann-Whitney U test gives **`p = 0.1408`** (due to daily variance), meaning the difference is suggestive rather than conclusively robust across all days.

![Google Campaign Breakdown](output/charts/04_google_campaign_type_breakdown.png)

### Insight 4: Genuine Efficiency Gains from Q4 2024 to Spring 2025
Comparing Q4 2024 (`Oct–Dec 2024`) vs. Spring 2025 (`Mar–Jun 2025`):
- **Meta Ads:** CPA dropped from **`$309.18` → `$146.65`**, and ROAS rose from **`0.90x` → `2.24x`** (Mann-Whitney **`p = 8.97e-14`**).
- **Google Ads:** CPA dropped from **`$207.96` → `$102.19`**, and ROAS rose from **`2.04x` → `4.14x`** (Mann-Whitney **`p = 1.53e-07`**).

---

## 4. Data Quality Audit

![Data Quality Audit](output/charts/05_data_quality_audit.png)

- **Duplicate rows removed:** `40` rows (`2025-02-03` to `2025-02-06`) in `meta_ads.csv`; `36` rows (`2025-02-03` to `2025-02-06`) in `google_ads.csv`.
- **Missing calendar dates flagged:** `2024-12-17`, `2024-12-18`, `2024-12-19` (both platforms) and `2024-10-24` (Google Ads).

---

## 5. Recommendations for Next Month

1. **Cut or restructure `Prospecting | Finance ops interests` (`$48.1K` spend, `0.50x` ROAS):** Reallocate budget toward `Search | Category | AP automation` (`2.84x` ROAS), `Search | Competitors | US` (`3.45x` ROAS), and `Retargeting | Site visitors 30d` (`4.19x` ROAS).
2. **Stop optimizing Meta toward `Lead form | AP automation guide` CPA:** Shift lead-gen reporting from raw CPA to **Value-Weighted CPA / ROAS** so cheap `$147` ebook leads don't mask `$393` demo leads.
3. **Scale `Social Proof` & `Founder video` creative angles** in prospecting/retargeting, and pause `Video – Demo walkthrough` (`0.38x` ROAS) and `Static – Stop chasing approvals` (`0.59x` ROAS) in cold interest audiences.
4. **Fix the ETL / export pipeline** to deduplicate `(date, campaign, ad_group/ad)` keys and alert on missing ingestion dates.

---

## How to Run Locally

### 1. Launch Interactive Dashboard (`http://localhost:8501`)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run dashboard.py
```
Running `streamlit run dashboard.py` automatically starts a local server and prints a clickable `http://localhost:8501` link in the terminal with interactive date constraints, platform/campaign/creative filters, a Raw vs. Deduplicated toggle, and Plotly charts.

### 2. Generate Static Charts & JSON Summary (CLI)
```bash
python analyze_report.py
```

Outputs are written to:
- `output/summary_metrics.json`
- `output/charts/01_executive_platform_trends.png` through `05_data_quality_audit.png`
