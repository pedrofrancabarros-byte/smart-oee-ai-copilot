# Smart OEE Loss Tree & AI Shift Copilot

> **Live Interactive Demo:** [Launch Streamlit App](https://smart-oee-ai-copilot-zhpqfwkebwylv7sakvzzmv.streamlit.app/) *(no setup required — runs directly in your browser)*

An end-to-end Operational Excellence & Industrial Analytics platform (**SQL + Python + Hybrid LLM + Streamlit**) designed for high-speed multi-station manufacturing lines (FMCG, MedTech, and Precision Micro-Machining in French-speaking Switzerland).

It bridges the gap between **MES shopfloor telemetry** and **ERP financial parameters**, transforms unstructured bilingual (**EN/FR**) operator shift logs into standardized **TPM Loss Categories**, isolates the serial line bottleneck via the **Theory of Constraints**, and quantifies Lean/SMED improvements in **CHF**.

---

## Business Problem Solved

1. **MES "Dark Data" & Bilingual Noise:** Standard MES tools record stoppage durations, while true root causes remain buried in hurried free-text comments (`UNCODED` / `OTHER_STOP`) written across French and English.
2. **Manual Engineering Overhead:** Process and CI engineers spend hours every week exporting tables, cleaning text logs manually in spreadsheets, and debating functional ownership (Maintenance vs. Production vs. Internal Logistics vs. Quality).
3. **Unprioritized CI Initiatives:** Without linking a standardized **TPM Loss Tree** to hourly line overhead and SKU contribution margins, teams fix the loudest issue instead of the bottleneck driving throughput loss.

---

## System Architecture

```text
[MES Shopfloor Logs (EN/FR)] + [ERP SKU Margins & Hourly Overhead]
                             │
                             ▼
            Relational SQLite Database (sql/schema.sql)
   5 Normalized Tables: stations, products, shifts, production_runs, downtime_events
                             │
             ┌───────────────┴───────────────┐
             ▼                               ▼
   Operational SQL Analytics        Hybrid AI Shift Copilot
    (sql/oee_analytics.sql)          (src/ai_classifier.py)
  • Shift OEE (A × P × Q)         • Semantic deduplication (-97.9% LLM calls)
  • Station Pareto (Window Func)  • Google Gemini API + Bilingual NLP fallback
  • Dark Data & TPM Audit         • Strict TPM schema validation + Confidence score
             │                               │
             └───────────────┬───────────────┘
                             ▼
      Interactive Executive Web App (app.py — Streamlit + Plotly)
   OEE Loss Tree Waterfall • Dark Data Audit • Live EN/FR Tester • SMED ROI Simulator (CHF)
```

---

## Key Technical & Engineering Highlights

* **Normalized Relational Schema (`sql/schema.sql`):** 5 linked MES/ERP tables with foreign-key enforcement, analytical indexes, configurable serial line stations, and dedicated AI audit columns (`ai_confidence`, `classification_source`).
* **Advanced Analytical SQL (`sql/oee_analytics.sql`):** Production-grade queries using CTEs, multi-table joins, Theory of Constraints bottleneck detection (`MIN(ideal_rate_per_min)`), and window functions (`SUM() OVER`) for cumulative Pareto rankings.
* **Cost-Efficient & Resilient AI Pipeline (`src/ai_classifier.py`):**
  * **Semantic Deduplication:** Batches unique `(mes_raw_code, operator_note)` patterns before calling the LLM — reducing 1,095 raw events to 23 unique patterns (**-97.9% API calls**).
  * **Zero-Downtime Hybrid Fallback:** Seamlessly switches between live **Google Gemini API** (`AI_LLM`) and a deterministic bilingual **EN/FR NLP engine** (`Rule_Fallback`) if running offline or during transient API errors (`429`/`503`).
* **CFO-Ready SMED & ROI Simulator (`app.py`):** Evaluates operational improvements (changeover SMED, sensor micro-stops, preventive maintenance) across two distinct financial lenses without double counting:
  * **Direct Overhead Savings (CHF/yr):** Cost-center perspective (`Recovered Hours × Line Cost/h`).
  * **Throughput Margin Unlocked (CHF/yr):** Sold-out demand perspective (`Incremental Good Units × Weighted Unit Margin`).

---

## Repository Structure

```text
smart-oee-ai-copilot/
├── app.py                     # Streamlit executive dashboard, Line Configurator & ROI simulator
├── requirements.txt           # Lightweight runtime dependencies (Streamlit, Pandas, Plotly)
├── sql/
│   ├── schema.sql             # 5-table normalized MES + ERP relational schema
│   └── oee_analytics.sql      # Shift OEE, Station Pareto, Dark Data & TPM summary queries
├── src/
│   ├── data_generator.py      # 90-day configurable factory simulator (3 Swiss industry presets)
│   └── ai_classifier.py       # Hybrid EN/FR TPM classifier & AI Shift Handover generator
└── data/
    └── oee_factory.db         # Pre-populated 90-day SQLite database
```

---

## Run Locally

```bash
git clone https://github.com/<pedrofrancabarros-byte>/smart-oee-ai-copilot.git
cd smart-oee-ai-copilot
pip install -r requirements.txt
streamlit run app.py
```

*(Optional)* Set `GEMINI_API_KEY` as an environment variable or enter it directly in the app sidebar to run live Gemini classifications; otherwise, the app operates automatically using the built-in bilingual NLP fallback engine.