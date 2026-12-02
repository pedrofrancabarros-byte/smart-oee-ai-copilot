-- ============================================================================
-- Smart OEE Loss Tree & AI Shift Copilot - Relational Database Schema (SQLite)
-- Models a configurable serial manufacturing line combining MES & ERP entities
-- ============================================================================

PRAGMA foreign_keys = ON;

-- 1. Configurable Production Line Stations
CREATE TABLE IF NOT EXISTS stations (
    station_id INTEGER PRIMARY KEY AUTOINCREMENT,
    station_code TEXT NOT NULL UNIQUE,        -- e.g., 'ST-01'
    station_name TEXT NOT NULL,               -- e.g., 'High-Speed Blister Packing'
    sequence_order INTEGER NOT NULL,          -- Position along the serial line (1, 2, 3...)
    ideal_rate_per_min REAL NOT NULL,         -- Nominal speed (units/minute)
    is_active INTEGER NOT NULL DEFAULT 1      -- 1 = active, 0 = disabled
);

-- 2. Product / SKU Catalog (ERP Financial Parameters)
CREATE TABLE IF NOT EXISTS products (
    product_id INTEGER PRIMARY KEY AUTOINCREMENT,
    sku_code TEXT NOT NULL UNIQUE,            -- e.g., 'SKU-A100'
    product_name TEXT NOT NULL,               -- e.g., 'Precision Injector Pack'
    unit_margin_chf REAL NOT NULL,            -- Contribution margin per good unit (CHF)
    scrap_cost_chf REAL NOT NULL              -- Direct material/rework cost per scrap unit (CHF)
);

-- 3. Shift Schedule & Planned Production Time
CREATE TABLE IF NOT EXISTS shifts (
    shift_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shift_date TEXT NOT NULL,                 -- ISO-8601 format: 'YYYY-MM-DD'
    shift_name TEXT NOT NULL CHECK (shift_name IN ('Morning', 'Afternoon', 'Night')),
    supervisor_name TEXT NOT NULL,
    planned_time_min REAL NOT NULL,           -- Scheduled time minus planned breaks (e.g., 450 min)
    line_cost_per_hour_chf REAL NOT NULL      -- Operating overhead per hour (CHF/h)
);

-- 4. Production Output Runs (Links Shifts & Products)
CREATE TABLE IF NOT EXISTS production_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shift_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    planned_run_time_min REAL NOT NULL,       -- Planned time allocated to this SKU in the shift
    actual_operating_time_min REAL NOT NULL,  -- Run time after subtracting downtime losses
    total_units_produced INTEGER NOT NULL,
    good_units INTEGER NOT NULL,
    scrap_units INTEGER NOT NULL,
    FOREIGN KEY (shift_id) REFERENCES shifts(shift_id) ON DELETE CASCADE,
    FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE RESTRICT
);

-- 5. MES Downtime Events & AI Classification Output
CREATE TABLE IF NOT EXISTS downtime_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shift_id INTEGER NOT NULL,
    station_id INTEGER NOT NULL,
    start_timestamp TEXT NOT NULL,            -- ISO-8601: 'YYYY-MM-DD HH:MM:SS'
    duration_min REAL NOT NULL,
    mes_raw_code TEXT NOT NULL,               -- e.g., 'UNCODED', 'PLC_ALM_12', 'CHANGEOVER'
    operator_note TEXT,                       -- Unstructured EN/FR free-text log from shopfloor
    -- Columns populated by the AI Shift Copilot pipeline:
    tpm_category TEXT DEFAULT 'Unclassified', -- One of the TPM Loss Categories
    root_cause_tag TEXT,                      -- Standardized short tag (e.g., 'Optical Sensor Jam')
    responsible_team TEXT,                    -- 'Maintenance', 'Production', 'Internal Logistics', 'Quality'
    ai_confidence REAL,                       -- Model confidence score (0.0 to 1.0)
    classification_source TEXT DEFAULT 'Pending', -- 'Pending', 'AI_LLM', 'Rule_Fallback', 'Human_Verified'
    FOREIGN KEY (shift_id) REFERENCES shifts(shift_id) ON DELETE CASCADE,
    FOREIGN KEY (station_id) REFERENCES stations(station_id) ON DELETE CASCADE
);

-- Indexes to optimize analytical queries and dashboard filtering
CREATE INDEX IF NOT EXISTS idx_runs_shift ON production_runs(shift_id);
CREATE INDEX IF NOT EXISTS idx_events_shift ON downtime_events(shift_id);
CREATE INDEX IF NOT EXISTS idx_events_station ON downtime_events(station_id);
CREATE INDEX IF NOT EXISTS idx_events_tpm ON downtime_events(tpm_category);