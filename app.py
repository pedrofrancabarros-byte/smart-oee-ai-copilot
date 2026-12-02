"""
Smart OEE Loss Tree & AI Shift Copilot - Interactive Web Application (Streamlit)
Connects the relational SQLite MES/ERP database, operational SQL analytics,
and hybrid bilingual (EN/FR) AI classification engine into an executive dashboard.
"""

import os
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ai_classifier import (
    DEFAULT_DB_PATH,
    classify_database_events,
    classify_single_note,
    generate_shift_handover_brief,
)
from src.data_generator import (
    DEFAULT_SCHEMA_PATH,
    INDUSTRY_PRESETS,
    generate_factory_database,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart OEE Loss Tree & AI Shift Copilot",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.65rem; font-weight: 700; }
    .copilot-card {
        background-color: #f8fafc;
        border-left: 4px solid #0f766e;
        padding: 1rem 1.25rem;
        border-radius: 0.4rem;
        margin-top: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Database Initialization & Cached SQL Helpers
# ---------------------------------------------------------------------------
def ensure_database_ready(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Ensures the SQLite DB exists and has no unclassified pending events."""
    if not db_path.exists():
        generate_factory_database(db_path=db_path, schema_path=DEFAULT_SCHEMA_PATH)
        classify_database_events(db_path=db_path, reclassify_all=True)
        return

    conn = sqlite3.connect(db_path)
    pending = conn.execute(
        "SELECT COUNT(*) FROM downtime_events WHERE classification_source = 'Pending' OR tpm_category = 'Unclassified'"
    ).fetchone()[0]
    conn.close()
    if pending > 0:
        classify_database_events(db_path=db_path, reclassify_all=False)


def run_query(query: str, params: tuple = (), db_path: Path = DEFAULT_DB_PATH) -> pd.DataFrame:
    conn = sqlite3.connect(db_path)
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df


@st.cache_data(show_spinner=False)
def load_metadata(db_mtime: float) -> dict:
    stations_df = run_query(
        """
        SELECT station_id, station_code, station_name, sequence_order, ideal_rate_per_min, is_active
        FROM stations
        ORDER BY sequence_order
        """
    )
    date_bounds = run_query(
        "SELECT MIN(shift_date) AS min_date, MAX(shift_date) AS max_date, AVG(line_cost_per_hour_chf) AS avg_cost FROM shifts"
    ).iloc[0]
    shifts_list = run_query(
        """
        SELECT shift_id, shift_date, shift_name, supervisor_name
        FROM shifts
        ORDER BY shift_date DESC, shift_id DESC
        """
    )
    return {
        "stations": stations_df,
        "min_date": pd.to_datetime(date_bounds["min_date"]).date(),
        "max_date": pd.to_datetime(date_bounds["max_date"]).date(),
        "avg_hourly_cost": float(date_bounds["avg_cost"]),
        "shifts_list": shifts_list,
    }


@st.cache_data(show_spinner=False)
def load_analytics_bundle(
    start_date: str,
    end_date: str,
    selected_shifts: tuple[str, ...],
    db_mtime: float,
) -> dict:
    placeholders = ",".join(["?"] * len(selected_shifts))
    params = (start_date, end_date, *selected_shifts)

    # Overall KPIs & Theory of Constraints bottleneck
    overall_df = run_query(
        f"""
        WITH line_capacity AS (
            SELECT MIN(ideal_rate_per_min) AS bottleneck_rate
            FROM stations
            WHERE is_active = 1
        )
        SELECT
            COUNT(DISTINCT s.shift_date) AS active_days,
            COUNT(DISTINCT s.shift_id) AS total_shifts,
            SUM(r.planned_run_time_min) AS planned_min,
            SUM(r.actual_operating_time_min) AS operating_min,
            SUM(r.total_units_produced) AS total_units,
            SUM(r.good_units) AS good_units,
            SUM(r.scrap_units) AS scrap_units,
            SUM(r.scrap_units * p.scrap_cost_chf) AS total_scrap_cost_chf,
            SUM(r.good_units * p.unit_margin_chf) / NULLIF(SUM(r.good_units), 0) AS weighted_unit_margin_chf,
            AVG(s.line_cost_per_hour_chf) AS avg_hourly_cost_chf,
            lc.bottleneck_rate
        FROM production_runs r
        JOIN shifts s ON r.shift_id = s.shift_id
        JOIN products p ON r.product_id = p.product_id
        CROSS JOIN line_capacity lc
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        """,
        params,
    )

    # Query 1: Shift-level OEE breakdown
    shift_oee_df = run_query(
        f"""
        WITH line_capacity AS (
            SELECT MIN(ideal_rate_per_min) AS bottleneck_rate
            FROM stations
            WHERE is_active = 1
        )
        SELECT
            s.shift_name,
            COUNT(DISTINCT s.shift_id) AS total_shifts,
            ROUND(SUM(r.planned_run_time_min) / 60.0, 1) AS planned_hours,
            ROUND(SUM(r.actual_operating_time_min) / 60.0, 1) AS operating_hours,
            ROUND(100.0 * SUM(r.actual_operating_time_min) / NULLIF(SUM(r.planned_run_time_min), 0), 2) AS availability_pct,
            ROUND(100.0 * (SUM(r.total_units_produced) / lc.bottleneck_rate) / NULLIF(SUM(r.actual_operating_time_min), 0), 2) AS performance_pct,
            ROUND(100.0 * SUM(r.good_units) / NULLIF(SUM(r.total_units_produced), 0), 2) AS quality_pct,
            ROUND(
                100.0
                * (SUM(r.actual_operating_time_min) / NULLIF(SUM(r.planned_run_time_min), 0))
                * ((SUM(r.total_units_produced) / lc.bottleneck_rate) / NULLIF(SUM(r.actual_operating_time_min), 0))
                * (1.0 * SUM(r.good_units) / NULLIF(SUM(r.total_units_produced), 0)),
                2
            ) AS oee_pct,
            ROUND(SUM(r.scrap_units * p.scrap_cost_chf), 2) AS total_scrap_cost_chf
        FROM production_runs r
        JOIN shifts s ON r.shift_id = s.shift_id
        JOIN products p ON r.product_id = p.product_id
        CROSS JOIN line_capacity lc
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        GROUP BY s.shift_name
        ORDER BY oee_pct DESC
        """,
        params,
    )

    # Query 2: Station Bottleneck & Downtime Pareto Ranking
    station_pareto_df = run_query(
        f"""
        WITH station_losses AS (
            SELECT
                st.station_code,
                st.station_name,
                st.sequence_order,
                st.ideal_rate_per_min,
                COUNT(e.event_id) AS stop_count,
                ROUND(SUM(e.duration_min), 1) AS total_downtime_min,
                ROUND(AVG(e.duration_min), 1) AS avg_stop_min,
                ROUND(SUM((e.duration_min / 60.0) * s.line_cost_per_hour_chf), 2) AS direct_downtime_cost_chf
            FROM downtime_events e
            JOIN stations st ON e.station_id = st.station_id
            JOIN shifts s ON e.shift_id = s.shift_id
            WHERE s.shift_date BETWEEN ? AND ?
              AND s.shift_name IN ({placeholders})
            GROUP BY st.station_id
        )
        SELECT
            station_code,
            station_name,
            ideal_rate_per_min,
            stop_count,
            total_downtime_min,
            avg_stop_min,
            ROUND(100.0 * total_downtime_min / SUM(total_downtime_min) OVER (), 1) AS share_of_downtime_pct,
            ROUND(
                100.0 * SUM(total_downtime_min) OVER (ORDER BY total_downtime_min DESC)
                / SUM(total_downtime_min) OVER (),
                1
            ) AS cumulative_pareto_pct,
            direct_downtime_cost_chf
        FROM station_losses
        ORDER BY total_downtime_min DESC
        """,
        params,
    )

    # Query 3: MES Data Quality Audit ("Dark Data")
    mes_audit_df = run_query(
        f"""
        SELECT
            e.mes_raw_code,
            COUNT(e.event_id) AS event_count,
            ROUND(SUM(e.duration_min) / 60.0, 2) AS lost_hours,
            ROUND(100.0 * SUM(e.duration_min) / SUM(SUM(e.duration_min)) OVER (), 1) AS share_of_downtime_pct
        FROM downtime_events e
        JOIN shifts s ON e.shift_id = s.shift_id
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        GROUP BY e.mes_raw_code
        ORDER BY lost_hours DESC
        """,
        params,
    )

    # Query 4: TPM Loss Tree Summary
    tpm_summary_df = run_query(
        f"""
        SELECT
            e.tpm_category,
            e.responsible_team,
            COUNT(e.event_id) AS event_count,
            ROUND(SUM(e.duration_min), 1) AS lost_min,
            ROUND(SUM(e.duration_min) / 60.0, 2) AS lost_hours,
            ROUND(SUM((e.duration_min / 60.0) * s.line_cost_per_hour_chf), 2) AS direct_overhead_loss_chf,
            ROUND(AVG(e.ai_confidence), 2) AS avg_ai_confidence
        FROM downtime_events e
        JOIN shifts s ON e.shift_id = s.shift_id
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        GROUP BY e.tpm_category, e.responsible_team
        ORDER BY lost_hours DESC
        """,
        params,
    )

    # Root-cause breakdown
    root_cause_df = run_query(
        f"""
        SELECT
            e.tpm_category,
            e.root_cause_tag,
            e.responsible_team,
            COUNT(e.event_id) AS event_count,
            ROUND(SUM(e.duration_min) / 60.0, 2) AS lost_hours,
            ROUND(SUM((e.duration_min / 60.0) * s.line_cost_per_hour_chf), 2) AS direct_overhead_loss_chf
        FROM downtime_events e
        JOIN shifts s ON e.shift_id = s.shift_id
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        GROUP BY e.tpm_category, e.root_cause_tag, e.responsible_team
        ORDER BY lost_hours DESC
        """,
        params,
    )

    # Shift x TPM Category (used for SMED Night-shift targeting in Simulator)
    shift_tpm_df = run_query(
        f"""
        SELECT
            s.shift_name,
            e.tpm_category,
            ROUND(SUM(e.duration_min), 1) AS lost_min,
            COUNT(e.event_id) AS event_count,
            ROUND(AVG(e.duration_min), 1) AS avg_duration_min
        FROM downtime_events e
        JOIN shifts s ON e.shift_id = s.shift_id
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        GROUP BY s.shift_name, e.tpm_category
        """,
        params,
    )

    # Detailed classified event log
    events_log_df = run_query(
        f"""
        SELECT
            e.start_timestamp,
            s.shift_name,
            st.station_code,
            e.duration_min,
            e.mes_raw_code,
            e.operator_note,
            e.tpm_category,
            e.root_cause_tag,
            e.responsible_team,
            e.ai_confidence,
            e.classification_source
        FROM downtime_events e
        JOIN shifts s ON e.shift_id = s.shift_id
        JOIN stations st ON e.station_id = st.station_id
        WHERE s.shift_date BETWEEN ? AND ?
          AND s.shift_name IN ({placeholders})
        ORDER BY e.start_timestamp DESC
        LIMIT 250
        """,
        params,
    )

    return {
        "overall": overall_df.iloc[0],
        "shift_oee": shift_oee_df,
        "station_pareto": station_pareto_df,
        "mes_audit": mes_audit_df,
        "tpm_summary": tpm_summary_df,
        "root_cause": root_cause_df,
        "shift_tpm": shift_tpm_df,
        "events_log": events_log_df,
    }


# ---------------------------------------------------------------------------
# Bootstrapping
# ---------------------------------------------------------------------------
ensure_database_ready()
db_mtime = DEFAULT_DB_PATH.stat().st_mtime
meta = load_metadata(db_mtime)


# ---------------------------------------------------------------------------
# Sidebar: Filters, API Key & Interactive Line Configurator
# ---------------------------------------------------------------------------
st.sidebar.title("Control Panel")

# 1. Operational Scope Filters
st.sidebar.subheader("1. Operational Scope")
date_range = st.sidebar.date_input(
    "Date Range",
    value=(meta["min_date"], meta["max_date"]),
    min_value=meta["min_date"],
    max_value=meta["max_date"],
)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_dt, end_dt = date_range
else:
    start_dt = end_dt = date_range[0] if isinstance(date_range, tuple) else date_range

selected_shifts = st.sidebar.multiselect(
    "Shifts",
    options=["Morning", "Afternoon", "Night"],
    default=["Morning", "Afternoon", "Night"],
)

# 2. Optional Live Gemini API Key
st.sidebar.divider()
st.sidebar.subheader("2. AI Engine Settings")
default_env_key = os.getenv("GEMINI_API_KEY", "")
try:
    if not default_env_key and "GEMINI_API_KEY" in st.secrets:
        default_env_key = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

user_api_key = st.sidebar.text_input(
    "Google Gemini API Key (optional)",
    value="",
    type="password",
    help="Leave blank to use the deterministic bilingual (EN/FR) NLP fallback engine.",
)
active_api_key = (user_api_key or default_env_key).strip() or None
if active_api_key:
    st.sidebar.caption("Engine status: **Gemini Live API + Fallback**")
else:
    st.sidebar.caption("Engine status: **Offline Bilingual NLP Fallback**")

# 3. Editable Production Line Configurator
st.sidebar.divider()
st.sidebar.subheader("3. Production Line Configurator")
preset_names = list(INDUSTRY_PRESETS.keys())
selected_preset = st.sidebar.selectbox("Industry Preset", options=preset_names, index=0)
preset_cfg = INDUSTRY_PRESETS[selected_preset]

custom_hourly_cost = st.sidebar.number_input(
    "Line Operating Cost (CHF / hour)",
    min_value=100.0,
    max_value=2500.0,
    value=float(preset_cfg["line_cost_per_hour_chf"]),
    step=20.0,
)

preset_stations_df = pd.DataFrame(
    preset_cfg["stations"],
    columns=["station_code", "station_name", "sequence_order", "ideal_rate_per_min"],
)

with st.sidebar.expander("Edit Line Stations & Speeds", expanded=False):
    st.caption("Modify station speeds to shift the Theory of Constraints bottleneck, or add/remove rows.")
    edited_stations_df = st.data_editor(
        preset_stations_df,
        key=f"station_editor_{selected_preset}",
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        column_config={
            "station_code": st.column_config.TextColumn("Code", required=True),
            "station_name": st.column_config.TextColumn("Station Name", required=True),
            "sequence_order": st.column_config.NumberColumn("Seq", min_value=1, step=1, required=True),
            "ideal_rate_per_min": st.column_config.NumberColumn("Units/min", min_value=1.0, step=1.0, required=True),
        },
    )

if st.sidebar.button("Rebuild Factory DB & Re-Run AI", type="primary", use_container_width=True):
    clean_df = edited_stations_df.dropna(subset=["station_code", "station_name", "ideal_rate_per_min"]).copy()
    if clean_df.empty:
        st.sidebar.error("Add at least one valid station before rebuilding.")
    else:
        clean_df["sequence_order"] = range(1, len(clean_df) + 1)
        custom_stations = [
            (
                str(row["station_code"]).strip(),
                str(row["station_name"]).strip(),
                int(row["sequence_order"]),
                float(row["ideal_rate_per_min"]),
            )
            for _, row in clean_df.iterrows()
        ]
        with st.spinner("Generating 90-day MES/ERP database and classifying operator logs..."):
            generate_factory_database(
                db_path=DEFAULT_DB_PATH,
                schema_path=DEFAULT_SCHEMA_PATH,
                preset_name=selected_preset,
                custom_stations=custom_stations,
                line_cost_per_hour_chf=custom_hourly_cost,
                days=90,
                seed=42,
            )
            classify_database_events(
                db_path=DEFAULT_DB_PATH,
                api_key=active_api_key,
                reclassify_all=True,
            )
        st.cache_data.clear()
        st.rerun()

# Guard if user clears shift filter
if not selected_shifts:
    st.warning("Select at least one shift in the sidebar to display analytics.")
    st.stop()


# ---------------------------------------------------------------------------
# Load Filtered Analytics
# ---------------------------------------------------------------------------
data = load_analytics_bundle(
    start_date=start_dt.isoformat(),
    end_date=end_dt.isoformat(),
    selected_shifts=tuple(selected_shifts),
    db_mtime=db_mtime,
)

overall = data["overall"]
planned_min = float(overall["planned_min"] or 0.0)
operating_min = float(overall["operating_min"] or 0.0)
total_units = int(overall["total_units"] or 0)
good_units = int(overall["good_units"] or 0)
scrap_units = int(overall["scrap_units"] or 0)
bottleneck_rate = float(overall["bottleneck_rate"] or 1.0)
scrap_cost_chf = float(overall["total_scrap_cost_chf"] or 0.0)
weighted_margin_chf = float(overall["weighted_unit_margin_chf"] or 0.0)
avg_hourly_cost = float(overall["avg_hourly_cost_chf"] or meta["avg_hourly_cost"])
active_days = int(overall["active_days"] or 1)

availability = operating_min / planned_min if planned_min > 0 else 0.0
performance = (total_units / bottleneck_rate) / operating_min if operating_min > 0 else 0.0
quality = good_units / total_units if total_units > 0 else 0.0
oee = availability * performance * quality

total_downtime_hours = float(data["tpm_summary"]["lost_hours"].sum()) if not data["tpm_summary"].empty else 0.0
total_overhead_loss_chf = (
    float(data["tpm_summary"]["direct_overhead_loss_chf"].sum()) if not data["tpm_summary"].empty else 0.0
)
total_direct_loss_chf = total_overhead_loss_chf + scrap_cost_chf

bottleneck_row = meta["stations"].loc[meta["stations"]["ideal_rate_per_min"].idxmin()]


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Smart OEE Loss Tree & AI Shift Copilot")
st.caption(
    f"Serial Line Bottleneck (ToC): **{bottleneck_row['station_code']} — {bottleneck_row['station_name']}** "
    f"at **{bottleneck_rate:.0f} units/min** | Period: **{start_dt}** to **{end_dt}** ({active_days} days, "
    f"{int(overall['total_shifts'])} shifts) | Overhead: **CHF {avg_hourly_cost:,.0f}/h**"
)

tab1, tab2, tab3 = st.tabs(
    [
        "OEE & Loss Tree",
        "AI Shift Copilot & Dark Data",
        "SMED & Financial ROI Simulator",
    ]
)


# ===========================================================================
# TAB 1: OEE & LOSS TREE
# ===========================================================================
with tab1:
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Overall OEE", f"{oee * 100:.1f}%", delta=f"{(oee - 0.85) * 100:.1f} pp vs 85% WCM")
    k2.metric("Availability", f"{availability * 100:.1f}%")
    k3.metric("Performance", f"{performance * 100:.1f}%")
    k4.metric("Quality", f"{quality * 100:.1f}%")
    k5.metric("Unplanned Downtime", f"{total_downtime_hours:,.1f} h")
    k6.metric("Direct Financial Loss", f"CHF {total_direct_loss_chf:,.0f}", help="Downtime overhead + direct scrap material cost")

    st.divider()

    # 1. TPM OEE Loss Tree Waterfall
    st.subheader("TPM OEE Loss Tree Waterfall (Hours)")
    planned_h = planned_min / 60.0
    tpm_df = data["tpm_summary"].copy()

    wf_labels = ["Planned Time"]
    wf_values = [round(planned_h, 1)]
    wf_measures = ["absolute"]

    for _, row in tpm_df.iterrows():
        wf_labels.append(row["tpm_category"])
        wf_values.append(-round(float(row["lost_hours"]), 1))
        wf_measures.append("relative")

    # Keep waterfall strictly additive from planned_h down to net valuable time
    operating_h_wf = max(0.0, planned_h - float(tpm_df["lost_hours"].sum()))
    net_run_h = (total_units / bottleneck_rate) / 60.0
    valuable_h = (good_units / bottleneck_rate) / 60.0
    speed_loss_h = max(0.0, operating_h_wf - net_run_h)
    quality_loss_h = max(0.0, net_run_h - valuable_h)

    wf_labels.extend(["Operating Time", "Speed / Performance Loss", "Scrap / Quality Loss", "Net Valuable Time (OEE)"])
    wf_values.extend([0, -round(speed_loss_h, 1), -round(quality_loss_h, 1), 0])
    wf_measures.extend(["total", "relative", "relative", "total"])

    wf_text = []
    for label, val, meas in zip(wf_labels, wf_values, wf_measures):
        if meas == "absolute":
            wf_text.append(f"{planned_h:,.0f} h<br>(100%)")
        elif label == "Operating Time":
            wf_text.append(f"{operating_h_wf:,.0f} h<br>({100 * operating_h_wf / planned_h:.1f}%)")
        elif label == "Net Valuable Time (OEE)":
            wf_text.append(f"{valuable_h:,.0f} h<br>({oee * 100:.1f}% OEE)")
        else:
            wf_text.append(f"{val:,.1f} h")

    fig_wf = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=wf_measures,
            x=wf_labels,
            y=wf_values,
            text=wf_text,
            textposition="outside",
            connector={"line": {"color": "#94a3b8", "width": 1.2}},
            decreasing={"marker": {"color": "#e11d48"}},
            increasing={"marker": {"color": "#0284c7"}},
            totals={"marker": {"color": "#0f766e"}},
        )
    )
    fig_wf.update_layout(
        height=430,
        margin=dict(t=35, b=20, l=20, r=20),
        yaxis_title="Hours",
        showlegend=False,
    )
    st.plotly_chart(fig_wf, use_container_width=True)

    # 2. Shift OEE Comparison & Station Bottleneck Pareto
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("OEE Breakdown by Shift")
        shift_df = data["shift_oee"].copy()
        melted = shift_df.melt(
            id_vars=["shift_name"],
            value_vars=["availability_pct", "performance_pct", "quality_pct", "oee_pct"],
            var_name="Metric",
            value_name="Percent",
        )
        metric_labels = {
            "availability_pct": "Availability %",
            "performance_pct": "Performance %",
            "quality_pct": "Quality %",
            "oee_pct": "OEE %",
        }
        melted["Metric"] = melted["Metric"].map(metric_labels)

        fig_shift = px.bar(
            melted,
            x="shift_name",
            y="Percent",
            color="Metric",
            barmode="group",
            text=melted["Percent"].map(lambda v: f"{v:.1f}%"),
            color_discrete_sequence=["#38bdf8", "#818cf8", "#34d399", "#0f766e"],
            category_orders={"shift_name": ["Morning", "Afternoon", "Night"]},
        )
        fig_shift.update_traces(textposition="outside")
        fig_shift.update_layout(
            height=370,
            yaxis=dict(range=[0, 110], title="%"),
            xaxis_title="Shift",
            legend_title="",
            margin=dict(t=20, b=20),
        )
        st.plotly_chart(fig_shift, use_container_width=True)

    with col_right:
        st.subheader("Station Downtime Pareto Ranking")
        st_df = data["station_pareto"].copy()
        st_df["station_label"] = st_df["station_code"] + " (" + st_df["ideal_rate_per_min"].astype(int).astype(str) + " u/m)"

        fig_pareto = go.Figure()
        fig_pareto.add_trace(
            go.Bar(
                x=st_df["station_label"],
                y=st_df["total_downtime_min"] / 60.0,
                name="Lost Hours",
                marker_color="#0284c7",
                text=(st_df["total_downtime_min"] / 60.0).map(lambda h: f"{h:.1f} h"),
                textposition="outside",
            )
        )
        fig_pareto.add_trace(
            go.Scatter(
                x=st_df["station_label"],
                y=st_df["cumulative_pareto_pct"],
                name="Cumulative %",
                yaxis="y2",
                mode="lines+markers+text",
                text=st_df["cumulative_pareto_pct"].map(lambda p: f"{p:.0f}%"),
                textposition="top center",
                line=dict(color="#e11d48", width=2.5),
            )
        )
        fig_pareto.update_layout(
            height=370,
            yaxis=dict(title="Lost Hours"),
            yaxis2=dict(title="Cumulative %", overlaying="y", side="right", range=[0, 112]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=25, b=20),
        )
        st.plotly_chart(fig_pareto, use_container_width=True)

    with st.expander("View SQL Station & Shift Summary Tables"):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown("**Shift Performance & Scrap Cost (CHF)**")
            st.dataframe(shift_df, use_container_width=True, hide_index=True)
        with t_col2:
            st.markdown("**Station Pareto & Direct Overhead Loss (CHF)**")
            st.dataframe(st_df.drop(columns=["station_label"]), use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: AI SHIFT COPILOT & DARK DATA AUDIT
# ===========================================================================
with tab2:
    mes_df = data["mes_audit"]
    dark_share = float(
        mes_df.loc[mes_df["mes_raw_code"].isin(["UNCODED", "OTHER_STOP"]), "share_of_downtime_pct"].sum()
    )
    avg_conf = float(data["tpm_summary"]["avg_ai_confidence"].mean()) if not data["tpm_summary"].empty else 0.0
    total_events_filtered = int(data["tpm_summary"]["event_count"].sum()) if not data["tpm_summary"].empty else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MES Dark Data Uncovered", f"{dark_share:.1f}%", help="Downtime hidden in UNCODED / OTHER_STOP before AI")
    c2.metric("Classified Events", f"{total_events_filtered:,}")
    c3.metric("Avg AI Confidence", f"{avg_conf * 100:.1f}%")
    c4.metric("Teams Mapped", f"{data['tpm_summary']['responsible_team'].nunique()} Functions")

    st.divider()

    # Before vs After AI comparison
    col_before, col_after = st.columns(2)

    with col_before:
        st.subheader("Before AI: Raw MES Downtime Codes")
        fig_mes = px.bar(
            mes_df,
            x="lost_hours",
            y="mes_raw_code",
            orientation="h",
            text=mes_df.apply(lambda r: f"{r['lost_hours']:.1f} h ({r['share_of_downtime_pct']:.1f}%)", axis=1),
            color=mes_df["mes_raw_code"].isin(["UNCODED", "OTHER_STOP"]),
            color_discrete_map={True: "#e11d48", False: "#64748b"},
            labels={"lost_hours": "Lost Hours", "mes_raw_code": "Raw MES Code"},
        )
        fig_mes.update_traces(textposition="outside")
        fig_mes.update_layout(
            height=340,
            showlegend=False,
            yaxis={"categoryorder": "total ascending"},
            margin=dict(t=15, b=20, r=60),
        )
        st.plotly_chart(fig_mes, use_container_width=True)

    with col_after:
        st.subheader("After AI: Standardized TPM Loss Tree")
        tpm_bar = data["tpm_summary"].copy()
        fig_tpm = px.bar(
            tpm_bar,
            x="lost_hours",
            y="tpm_category",
            color="responsible_team",
            orientation="h",
            text=tpm_bar.apply(lambda r: f"{r['lost_hours']:.1f} h | CHF {r['direct_overhead_loss_chf']:,.0f}", axis=1),
            labels={"lost_hours": "Lost Hours", "tpm_category": "TPM Category", "responsible_team": "Owner"},
            color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig_tpm.update_traces(textposition="outside")
        fig_tpm.update_layout(
            height=340,
            yaxis={"categoryorder": "total ascending"},
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(t=25, b=20, r=80),
        )
        st.plotly_chart(fig_tpm, use_container_width=True)

    # Root Cause Treemap
    st.subheader("Root-Cause Tag Hierarchy by Responsible Team (CHF Overhead Loss)")
    rc_df = data["root_cause"]
    if not rc_df.empty:
        fig_tree = px.treemap(
            rc_df,
            path=["responsible_team", "tpm_category", "root_cause_tag"],
            values="direct_overhead_loss_chf",
            color="lost_hours",
            color_continuous_scale="Tealgrn",
            hover_data={"event_count": True, "lost_hours": ":.1f", "direct_overhead_loss_chf": ":,.0f"},
        )
        fig_tree.update_layout(height=390, margin=dict(t=15, b=10, l=10, r=10))
        st.plotly_chart(fig_tree, use_container_width=True)

    st.divider()

    # Live Bilingual Operator Note Tester + Shift Handover Copilot
    col_live, col_handover = st.columns(2)

    with col_live:
        st.subheader("Live Bilingual Note Tester (EN / FR)")
        st.caption("Test the hybrid AI classifier on any realistic shopfloor operator log.")

        sample_notes = {
            "Custom input": "",
            "FR — Sensor Jam (ST-04)": "Bourrage capteur optique sortie emballeuse lot 42 - reset manuel 9 min",
            "FR — Film Starvation": "Attente cariste pour bobine film aluminium, ligne à l'arrêt 18 min",
            "EN — Night Shift Changeover": "Format changeover to SKU-C300, missing torque wrench delayed die lock",
            "EN — Vision Quality Drift": "High cosmetic reject spike on vision camera after startup, QA called",
        }
        chosen_sample = st.selectbox("Quick Examples", options=list(sample_notes.keys()))
        default_text = (
            sample_notes[chosen_sample]
            if chosen_sample != "Custom input"
            else "Bourrage capteur optique sortie emballeuse lot 42 - reset 12 min"
        )

        test_note = st.text_area("Operator Shift Note (EN or FR)", value=default_text, height=85)
        test_mes_code = st.selectbox("Raw MES Code", options=["UNCODED", "OTHER_STOP", "CHANGEOVER", "PLC_ALM_14", "PLC_MINOR"])

        if st.button("Classify Note Now", type="primary"):
            if not test_note.strip():
                st.warning("Enter an operator note first.")
            else:
                with st.spinner("Classifying shopfloor log..."):
                    result = classify_single_note(
                        operator_note=test_note.strip(),
                        mes_raw_code=test_mes_code,
                        api_key=active_api_key,
                    )
                r1, r2 = st.columns(2)
                r1.success(f"**TPM Category:** {result['tpm_category']}")
                r2.info(f"**Owner:** {result['responsible_team']}")
                st.write(
                    f"**Standardized Root Cause:** `{result['root_cause_tag']}`  |  "
                    f"**Confidence:** `{result['ai_confidence'] * 100:.0f}%`  |  "
                    f"**Source:** `{result['classification_source']}`"
                )

    with col_handover:
        st.subheader("AI Shift Handover Brief")
        st.caption("Generates an executive 4-bullet Tier-1 handover summary for the incoming supervisor.")

        shifts_options = meta["shifts_list"].head(30).copy()
        shifts_options["label"] = (
            shifts_options["shift_date"]
            + " | "
            + shifts_options["shift_name"]
            + " ("
            + shifts_options["supervisor_name"]
            + ")"
        )
        selected_shift_label = st.selectbox("Select Shift to Summarize", options=shifts_options["label"].tolist())
        selected_shift_id = int(
            shifts_options.loc[shifts_options["label"] == selected_shift_label, "shift_id"].iloc[0]
        )

        if st.button("Generate Handover Brief", type="secondary"):
            with st.spinner("Synthesizing shift logs & production KPIs..."):
                brief_md = generate_shift_handover_brief(
                    db_path=DEFAULT_DB_PATH,
                    shift_id=selected_shift_id,
                    api_key=active_api_key,
                )
            st.markdown(f"<div class='copilot-card'>{brief_md}</div>", unsafe_allow_html=True)
        else:
            brief_md = generate_shift_handover_brief(
                db_path=DEFAULT_DB_PATH,
                shift_id=selected_shift_id,
                api_key=None,  # Fast deterministic preview on initial render
            )
            st.markdown(f"<div class='copilot-card'>{brief_md}</div>", unsafe_allow_html=True)

    with st.expander("Inspect Classified MES Downtime Log (Latest 250 Events)"):
        st.dataframe(data["events_log"], use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 3: SMED & FINANCIAL ROI SIMULATOR
# ===========================================================================
with tab3:
    st.subheader("Operational Excellence & Financial Impact Simulator (CHF)")
    st.caption(
        "Simulate targeted Lean / TPM initiatives and quantify recovered capacity, OEE uplift, "
        "direct overhead savings, and incremental contribution margin."
    )

    shift_tpm_df = data["shift_tpm"]

    def get_loss_min(category: str, shift_filter: str | None = None) -> float:
        sub = shift_tpm_df[shift_tpm_df["tpm_category"] == category]
        if shift_filter:
            sub = sub[sub["shift_name"] == shift_filter]
        return float(sub["lost_min"].sum())

    total_smed_min = get_loss_min("Setup & Adjustment (SMED)")
    night_smed_min = get_loss_min("Setup & Adjustment (SMED)", shift_filter="Night")
    total_minor_min = get_loss_min("Idling & Minor Stops")
    total_breakdown_min = get_loss_min("Equipment Failure / Breakdown")

    # Quick diagnostic callout for Night Shift SMED gap
    smed_by_shift = shift_tpm_df[shift_tpm_df["tpm_category"] == "Setup & Adjustment (SMED)"]
    if not smed_by_shift.empty and "Night" in smed_by_shift["shift_name"].values:
        night_avg = float(smed_by_shift.loc[smed_by_shift["shift_name"] == "Night", "avg_duration_min"].iloc[0])
        day_df = smed_by_shift[smed_by_shift["shift_name"] != "Night"]
        if not day_df.empty:
            day_avg = float(day_df["lost_min"].sum() / day_df["event_count"].sum())
            gap_pct = ((night_avg - day_avg) / day_avg) * 100.0 if day_avg > 0 else 0.0
            st.info(
                f"**SQL Diagnostic Insight:** Night-shift changeovers average **{night_avg:.1f} min** vs. "
                f"**{day_avg:.1f} min** on Day shifts (**+{gap_pct:.0f}% slower**). Standardizing external setup & "
                f"tooling shadow boards (SMED) is the highest-leverage quick win."
            )

    # Simulation Sliders
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        smed_cut_pct = st.slider("SMED Changeover Reduction (%)", 0, 60, 30, 5)
        smed_scope = st.radio("SMED Scope", ["All Shifts", "Night Shift Only"], horizontal=True)
    with s2:
        minor_cut_pct = st.slider("Minor Stops / Sensor Fix (%)", 0, 60, 25, 5)
    with s3:
        breakdown_cut_pct = st.slider("Preventive Maint. Breakdown Cut (%)", 0, 50, 15, 5)
    with s4:
        capex_chf = st.number_input("Program Investment / CapEx (CHF)", min_value=0, max_value=500000, value=25000, step=5000)

    # Compute Recovered Capacity & Financials
    smed_base = night_smed_min if smed_scope == "Night Shift Only" else total_smed_min
    saved_smed_min = smed_base * (smed_cut_pct / 100.0)
    saved_minor_min = total_minor_min * (minor_cut_pct / 100.0)
    saved_breakdown_min = total_breakdown_min * (breakdown_cut_pct / 100.0)

    total_saved_min_period = saved_smed_min + saved_minor_min + saved_breakdown_min
    total_saved_hours_period = total_saved_min_period / 60.0

    annual_factor = 365.0 / max(active_days, 1)
    annual_saved_hours = total_saved_hours_period * annual_factor

    sim_operating_min = min(planned_min, operating_min + total_saved_min_period)
    sim_availability = sim_operating_min / planned_min if planned_min > 0 else 0.0
    sim_oee = sim_availability * performance * quality
    oee_delta_pp = (sim_oee - oee) * 100.0

    # Two distinct, CFO-ready financial lenses (avoiding double counting)
    annual_overhead_savings_chf = annual_saved_hours * avg_hourly_cost
    annual_extra_good_units = annual_saved_hours * 60.0 * bottleneck_rate * performance * quality
    annual_margin_unlocked_chf = annual_extra_good_units * weighted_margin_chf

    payback_overhead_months = (
        (capex_chf / (annual_overhead_savings_chf / 12.0)) if annual_overhead_savings_chf > 0 else float("inf")
    )
    payback_margin_months = (
        (capex_chf / (annual_margin_unlocked_chf / 12.0)) if annual_margin_unlocked_chf > 0 else float("inf")
    )

    st.divider()
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Projected OEE", f"{sim_oee * 100:.1f}%", delta=f"+{oee_delta_pp:.1f} pp")
    m2.metric("Recovered Capacity", f"{annual_saved_hours:,.0f} h/yr", delta=f"{total_saved_hours_period:.1f} h in period")
    m3.metric(
        "Direct Overhead Saved",
        f"CHF {annual_overhead_savings_chf:,.0f}/yr",
        help="Cost-center lens: recovered hours x line overhead rate (CHF/h).",
    )
    m4.metric(
        "Throughput Margin Unlocked",
        f"CHF {annual_margin_unlocked_chf:,.0f}/yr",
        help=f"Sold-out demand lens: +{annual_extra_good_units:,.0f} extra good units/yr x CHF {weighted_margin_chf:.2f} avg margin.",
    )
    m5.metric(
        "Payback (Overhead Lens)",
        f"{payback_overhead_months:.1f} mos" if payback_overhead_months < 120 else "N/A",
        delta=f"{payback_margin_months:.1f} mos (Margin lens)" if payback_margin_months < 120 else None,
        delta_color="off",
    )

    # Visual comparison: Baseline vs Simulated OEE & Savings Breakdown by Initiative
    sim_col1, sim_col2 = st.columns(2)

    with sim_col1:
        st.markdown("**Baseline vs. Projected OEE**")
        comp_df = pd.DataFrame(
            {
                "Scenario": ["Baseline", "Simulated"],
                "Availability %": [availability * 100, sim_availability * 100],
                "OEE %": [oee * 100, sim_oee * 100],
            }
        ).melt(id_vars="Scenario", var_name="KPI", value_name="Value")

        fig_comp = px.bar(
            comp_df,
            x="KPI",
            y="Value",
            color="Scenario",
            barmode="group",
            text=comp_df["Value"].map(lambda v: f"{v:.1f}%"),
            color_discrete_map={"Baseline": "#94a3b8", "Simulated": "#0f766e"},
        )
        fig_comp.update_traces(textposition="outside")
        fig_comp.update_layout(height=340, yaxis=dict(range=[0, 105], title="%"), margin=dict(t=20, b=20))
        st.plotly_chart(fig_comp, use_container_width=True)

    with sim_col2:
        st.markdown("**Annualized Direct Overhead Savings by Initiative (CHF)**")
        init_df = pd.DataFrame(
            {
                "Initiative": [
                    f"SMED ({smed_scope})",
                    "Minor Stops / Sensor Poka-Yoke",
                    "Preventive Maintenance (PM)",
                ],
                "Hours/yr": [
                    (saved_smed_min / 60.0) * annual_factor,
                    (saved_minor_min / 60.0) * annual_factor,
                    (saved_breakdown_min / 60.0) * annual_factor,
                ],
            }
        )
        init_df["Overhead Savings (CHF/yr)"] = init_df["Hours/yr"] * avg_hourly_cost

        fig_init = px.bar(
            init_df,
            x="Initiative",
            y="Overhead Savings (CHF/yr)",
            text=init_df.apply(lambda r: f"CHF {r['Overhead Savings (CHF/yr)']:,.0f}<br>({r['Hours/yr']:.0f} h)", axis=1),
            color="Initiative",
            color_discrete_sequence=["#0284c7", "#0f766e", "#f59e0b"],
        )
        fig_init.update_traces(textposition="outside")
        fig_init.update_layout(height=340, showlegend=False, margin=dict(t=20, b=20))
        st.plotly_chart(fig_init, use_container_width=True)
        