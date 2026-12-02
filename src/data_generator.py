"""
Smart OEE Loss Tree & AI Shift Copilot - Industrial Data Generator
Generates a realistic 90-day relational SQLite database (MES + ERP) for a
configurable serial manufacturing line with bilingual (EN/FR) shopfloor logs.
"""

import random
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "oee_factory.db"
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"

# Configurable industry presets (also used by the Streamlit Line Configurator in Step 4)
INDUSTRY_PRESETS = {
    "High-Speed Packaging (FMCG / PMI Style)": {
        "line_cost_per_hour_chf": 420.0,
        "stations": [
            ("ST-01", "Bulk Material Feeding", 1, 140.0),
            ("ST-02", "Precision Forming & Filling", 2, 125.0),
            ("ST-03", "Optical Quality Inspection", 3, 130.0),
            ("ST-04", "High-Speed Blister & Case Packing", 4, 120.0),
        ],
        "products": [
            ("SKU-A100", "Classic Pack 20s", 0.48, 0.22),
            ("SKU-B200", "Menthol Edition 20s", 0.54, 0.25),
            ("SKU-C300", "Reserve Export Format", 0.62, 0.30),
        ],
    },
    "MedTech Device Assembly (Medtronic / Ypsomed Style)": {
        "line_cost_per_hour_chf": 580.0,
        "stations": [
            ("ST-01", "Sub-Assembly Precision Feeder", 1, 75.0),
            ("ST-02", "Micro-Laser Welding", 2, 65.0),
            ("ST-03", "Leak & Vision Testing", 3, 70.0),
            ("ST-04", "Cleanroom Sterile Packaging", 4, 62.0),
        ],
        "products": [
            ("MED-101", "Auto-Injector Standard", 2.40, 1.35),
            ("MED-204", "Auto-Injector High-Dose", 2.85, 1.60),
            ("MED-309", "Insulin Pen Cartridge", 1.95, 1.10),
        ],
    },
    "Precision Micro-Machining (Biel / Neuchatel Style)": {
        "line_cost_per_hour_chf": 650.0,
        "stations": [
            ("ST-01", "CNC Automated Bar Feeding", 1, 55.0),
            ("ST-02", "5-Axis Micro-Milling", 2, 42.0),
            ("ST-03", "Ultrasonic Cleaning & Metrology", 3, 50.0),
            ("ST-04", "Automated Tray Packaging", 4, 48.0),
        ],
        "products": [
            ("MIC-01", "Titanium Gear Pinion", 4.50, 2.80),
            ("MIC-02", "Escapement Bridge Plate", 5.20, 3.40),
            ("MIC-03", "Micro-Connector Housing", 3.80, 2.10),
        ],
    },
}

SUPERVISORS = {
    "Morning": ["Marc Laurent", "Claire Rochat"],
    "Afternoon": ["Julien Favre", "Sophie Delacroix"],
    "Night": ["David Keller", "Nadia Benali"],
}

# Realistic bilingual (EN/FR) operator notes & raw MES codes
# Intentionally leaves TPM classification as 'Pending' for Step 3 (AI Classifier)
EVENT_TEMPLATES = {
    "breakdown": [
        ("PLC_ALM_14", "Surchauffe moteur convoyeur principal - intervention maintenance requise"),
        ("UNCODED", "Pneumatic actuator stuck on clamp #2, called maintenance tech"),
        ("PLC_ALM_08", "Rupture courroie entraînement, remplacement pièce en cours"),
        ("OTHER_STOP", "Servo drive fault E-402 after restart, waiting for electrician"),
        ("UNCODED", "Fuite air comprimé vanne principale - pression trop basse"),
    ],
    "changeover": [
        ("CHANGEOVER", "Changement de format SKU - réglage guides latéraux et centrage"),
        ("CHANGEOVER", "Line changeover to next batch, cleaning tooling & die swap"),
        ("UNCODED", "Changement bobine film + recalibration longueur coupe pour nouveau lot"),
        ("OTHER_STOP", "Setup adjustment after SKU switch, missing torque wrench delayed start"),
        ("CHANGEOVER", "Nettoyage complet et changement outillage entre deux références"),
    ],
    "minor_stop": [
        ("UNCODED", "Bourrage capteur optique sortie poste - reset manuel opérateur"),
        ("PLC_MINOR", "Micro-arrêt cellule photoélectrique, nettoyage lentille poussière"),
        ("UNCODED", "Label jam on applicator head, cleared in a few minutes"),
        ("OTHER_STOP", "Pièce mal orientée dans le bol vibrant, déblocage rapide"),
        ("UNCODED", "Sensor false trigger on reject chute, quick reset"),
    ],
    "material_shortage": [
        ("UNCODED", "Attente approvisionnement bobine film - appel cariste logistique"),
        ("OTHER_STOP", "Starved line: waiting for empty trays from warehouse"),
        ("UNCODED", "Manque cartons palettes vides en bord de ligne, retard magasin"),
        ("OTHER_STOP", "Raw material lot not released by QA yet, line waiting"),
    ],
    "quality_startup": [
        ("UNCODED", "Rebuts démarrage après changement lot, ajustement caméra vision"),
        ("OTHER_STOP", "High reject rate on vision check - recalibrating threshold"),
        ("UNCODED", "Défaut soudure thermique sur 15 pièces, réglage température tête"),
        ("OTHER_STOP", "Alignment drift causing cosmetic defects, QA check required"),
    ],
}


def generate_factory_database(
    db_path: Path = DEFAULT_DB_PATH,
    schema_path: Path = DEFAULT_SCHEMA_PATH,
    preset_name: str = "High-Speed Packaging (FMCG / PMI Style)",
    custom_stations: list[tuple[str, str, int, float]] | None = None,
    line_cost_per_hour_chf: float | None = None,
    days: int = 90,
    seed: int = 42,
) -> dict:
    """Builds a fresh SQLite database and populates 90 days of manufacturing data."""
    rng = random.Random(seed)
    preset = INDUSTRY_PRESETS[preset_name]

    stations_data = custom_stations if custom_stations else preset["stations"]
    products_data = preset["products"]
    hourly_cost = (
        line_cost_per_hour_chf
        if line_cost_per_hour_chf is not None
        else preset["line_cost_per_hour_chf"]
    )

    # Ensure data folder exists and start from a clean DB
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # 1. Execute schema.sql
    schema_sql = schema_path.read_text(encoding="utf-8")
    cursor.executescript(schema_sql)

    # 2. Insert stations
    cursor.executemany(
        """
        INSERT INTO stations (station_code, station_name, sequence_order, ideal_rate_per_min, is_active)
        VALUES (?, ?, ?, ?, 1)
        """,
        stations_data,
    )
    cursor.execute("SELECT station_id, sequence_order, ideal_rate_per_min FROM stations ORDER BY sequence_order")
    db_stations = cursor.fetchall()
    station_ids = [row[0] for row in db_stations]

    # Theory of Constraints: serial line ideal rate is governed by the slowest station
    line_ideal_rate = min(row[2] for row in db_stations)
    bottleneck_station_id = min(db_stations, key=lambda r: r[2])[0]
    last_station_id = db_stations[-1][0]

    # 3. Insert products
    cursor.executemany(
        """
        INSERT INTO products (sku_code, product_name, unit_margin_chf, scrap_cost_chf)
        VALUES (?, ?, ?, ?)
        """,
        products_data,
    )
    cursor.execute("SELECT product_id FROM products")
    product_ids = [row[0] for row in cursor.fetchall()]

    # 4. Simulate shifts, downtime events, and production runs
    start_date = datetime(2026, 8, 25)
    shift_definitions = [
        ("Morning", 6),
        ("Afternoon", 14),
        ("Night", 22),
    ]
    planned_shift_min = 450.0  # 8h shift minus 30 min planned break

    total_events = 0
    total_runs = 0

    for day_offset in range(days):
        current_date = start_date + timedelta(days=day_offset)
        date_str = current_date.strftime("%Y-%m-%d")

        for shift_name, start_hour in shift_definitions:
            supervisor = rng.choice(SUPERVISORS[shift_name])
            cursor.execute(
                """
                INSERT INTO shifts (shift_date, shift_name, supervisor_name, planned_time_min, line_cost_per_hour_chf)
                VALUES (?, ?, ?, ?, ?)
                """,
                (date_str, shift_name, supervisor, planned_shift_min, hourly_cost),
            )
            shift_id = cursor.lastrowid

            # Decide if this shift has a SKU changeover (65% of shifts)
            has_changeover = rng.random() < 0.65
            shift_events = []

            # Pattern 1 (Hidden Insight): Night shift has ~45% slower changeovers (SMED opportunity)
            if has_changeover:
                base_setup = rng.uniform(22.0, 34.0)
                if shift_name == "Night":
                    base_setup *= rng.uniform(1.35, 1.55)
                mes_code, note = rng.choice(EVENT_TEMPLATES["changeover"])
                shift_events.append((bottleneck_station_id, round(base_setup, 1), mes_code, note))

            # Generate 2 to 5 additional unplanned stops per shift
            num_extra = rng.randint(2, 5)
            for _ in range(num_extra):
                event_type = rng.choices(
                    ["minor_stop", "breakdown", "material_shortage", "quality_startup"],
                    weights=[0.46, 0.22, 0.18, 0.14],
                    k=1,
                )[0]

                if event_type == "minor_stop":
                    # Pattern 2 (Hidden Insight): Last station suffers chronic sensor micro-stops
                    st_id = last_station_id if rng.random() < 0.60 else rng.choice(station_ids)
                    duration = rng.uniform(3.0, 11.0)
                elif event_type == "breakdown":
                    st_id = bottleneck_station_id if rng.random() < 0.45 else rng.choice(station_ids)
                    duration = rng.uniform(18.0, 52.0)
                elif event_type == "material_shortage":
                    st_id = station_ids[0] if rng.random() < 0.65 else rng.choice(station_ids)
                    duration = rng.uniform(10.0, 28.0)
                else:
                    st_id = last_station_id if rng.random() < 0.50 else rng.choice(station_ids)
                    duration = rng.uniform(8.0, 20.0)

                mes_code, note = rng.choice(EVENT_TEMPLATES[event_type])
                shift_events.append((st_id, round(duration, 1), mes_code, note))

            # Cap total shift downtime so operating time remains realistic (max 210 min downtime)
            raw_downtime = sum(e[1] for e in shift_events)
            if raw_downtime > 210.0:
                scale = 210.0 / raw_downtime
                shift_events = [(s, round(d * scale, 1), c, n) for (s, d, c, n) in shift_events]

            total_downtime = round(sum(e[1] for e in shift_events), 1)
            operating_time = round(planned_shift_min - total_downtime, 1)

            # Insert downtime events with realistic timestamps
            shift_start_dt = current_date.replace(hour=start_hour, minute=0, second=0)
            for st_id, dur, mes_code, note in shift_events:
                event_dt = shift_start_dt + timedelta(minutes=rng.randint(10, 410))
                cursor.execute(
                    """
                    INSERT INTO downtime_events (
                        shift_id, station_id, start_timestamp, duration_min, mes_raw_code, operator_note
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (shift_id, st_id, event_dt.strftime("%Y-%m-%d %H:%M:%S"), dur, mes_code, note),
                )
                total_events += 1

            # Create 1 or 2 production runs for this shift
            run_splits = [0.55, 0.45] if has_changeover else [1.0]
            chosen_skus = rng.sample(product_ids, k=len(run_splits))

            for sku_id, ratio in zip(chosen_skus, run_splits):
                run_planned = round(planned_shift_min * ratio, 1)
                run_operating = round(operating_time * ratio, 1)

                # Performance factor (speed losses)
                perf_factor = rng.uniform(0.87, 0.96)
                if shift_name == "Night":
                    perf_factor -= 0.02

                total_units = max(1, int(run_operating * line_ideal_rate * perf_factor))

                # Scrap rate (slightly higher on Night shift)
                scrap_rate = rng.uniform(0.015, 0.038) + (0.008 if shift_name == "Night" else 0.0)
                scrap_units = int(round(total_units * scrap_rate))
                good_units = total_units - scrap_units

                cursor.execute(
                    """
                    INSERT INTO production_runs (
                        shift_id, product_id, planned_run_time_min, actual_operating_time_min,
                        total_units_produced, good_units, scrap_units
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (shift_id, sku_id, run_planned, run_operating, total_units, good_units, scrap_units),
                )
                total_runs += 1

    conn.commit()
    conn.close()

    return {
        "db_path": str(db_path),
        "preset": preset_name,
        "shifts": days * 3,
        "production_runs": total_runs,
        "downtime_events": total_events,
        "line_ideal_rate_per_min": line_ideal_rate,
    }


def print_sql_preview(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Runs a quick SQL check to confirm OEE metrics and MES coding gaps."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    print("\n--- SHIFT-LEVEL OEE BREAKDOWN (SQL CHECK) ---")
    rows = cursor.execute(
        """
        WITH line_capacity AS (
            SELECT MIN(ideal_rate_per_min) AS bottleneck_rate
            FROM stations
            WHERE is_active = 1
        )
        SELECT
            s.shift_name,
            ROUND(100.0 * SUM(r.actual_operating_time_min) / SUM(r.planned_run_time_min), 1) AS avail_pct,
            ROUND(100.0 * (SUM(r.total_units_produced) / lc.bottleneck_rate) / SUM(r.actual_operating_time_min), 1) AS perf_pct,
            ROUND(100.0 * SUM(r.good_units) / SUM(r.total_units_produced), 1) AS qual_pct,
            ROUND(
                100.0
                * (SUM(r.actual_operating_time_min) / SUM(r.planned_run_time_min))
                * ((SUM(r.total_units_produced) / lc.bottleneck_rate) / SUM(r.actual_operating_time_min))
                * (1.0 * SUM(r.good_units) / SUM(r.total_units_produced)),
                1
            ) AS oee_pct
        FROM production_runs r
        JOIN shifts s ON r.shift_id = s.shift_id
        CROSS JOIN line_capacity lc
        GROUP BY s.shift_name
        ORDER BY oee_pct DESC;
        """
    ).fetchall()

    print(f"{'Shift':<12} {'Avail %':>8} {'Perf %':>8} {'Qual %':>8} {'OEE %':>8}")
    print("-" * 48)
    for shift_name, avail, perf, qual, oee in rows:
        print(f"{shift_name:<12} {avail:>8.1f} {perf:>8.1f} {qual:>8.1f} {oee:>8.1f}")

    uncoded = cursor.execute(
        """
        SELECT
            ROUND(100.0 * SUM(CASE WHEN mes_raw_code IN ('UNCODED', 'OTHER_STOP') THEN duration_min ELSE 0 END) / SUM(duration_min), 1)
        FROM downtime_events;
        """
    ).fetchone()[0]
    print(f"\nDark Data Alert: {uncoded}% of total downtime is hidden under generic MES codes ('UNCODED' / 'OTHER_STOP').")
    conn.close()


if __name__ == "__main__":
    summary = generate_factory_database()
    print("Database generated successfully:")
    for key, value in summary.items():
        print(f"  - {key}: {value}")
    print_sql_preview()
    