-- ============================================================================
-- Smart OEE Loss Tree & AI Shift Copilot - Core Operational Analytics Queries
-- Demonstrates CTEs, Multi-Table Joins, Theory of Constraints & Window Functions
-- ============================================================================

-- QUERY 1: Shift-Level OEE Breakdown & Scrap Cost (CHF)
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
GROUP BY s.shift_name
ORDER BY oee_pct DESC;


-- QUERY 2: Station Bottleneck & Downtime Pareto Ranking (Window Functions)
WITH station_losses AS (
    SELECT
        st.station_code,
        st.station_name,
        st.ideal_rate_per_min,
        COUNT(e.event_id) AS stop_count,
        ROUND(SUM(e.duration_min), 1) AS total_downtime_min,
        ROUND(AVG(e.duration_min), 1) AS avg_stop_min,
        ROUND(SUM((e.duration_min / 60.0) * s.line_cost_per_hour_chf), 2) AS direct_downtime_cost_chf
    FROM downtime_events e
    JOIN stations st ON e.station_id = st.station_id
    JOIN shifts s ON e.shift_id = s.shift_id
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
ORDER BY total_downtime_min DESC;


-- QUERY 3: MES Data Quality Audit ("Dark Data" Hidden in Generic Codes)
SELECT
    mes_raw_code,
    COUNT(event_id) AS event_count,
    ROUND(SUM(duration_min), 1) AS total_downtime_min,
    ROUND(100.0 * SUM(duration_min) / SUM(SUM(duration_min)) OVER (), 1) AS share_of_downtime_pct
FROM downtime_events
GROUP BY mes_raw_code
ORDER BY total_downtime_min DESC;


-- QUERY 4: TPM Loss Tree Summary (Populated after AI Classification in Step 3)
SELECT
    e.tpm_category,
    e.responsible_team,
    COUNT(e.event_id) AS event_count,
    ROUND(SUM(e.duration_min) / 60.0, 2) AS lost_hours,
    ROUND(SUM((e.duration_min / 60.0) * s.line_cost_per_hour_chf), 2) AS direct_overhead_loss_chf,
    ROUND(AVG(e.ai_confidence), 2) AS avg_ai_confidence
FROM downtime_events e
JOIN shifts s ON e.shift_id = s.shift_id
GROUP BY e.tpm_category, e.responsible_team
ORDER BY lost_hours DESC;
