"""
Smart OEE Loss Tree & AI Shift Copilot - AI Classification & Handover Engine
Transforms unstructured bilingual (EN/FR) shopfloor downtime logs into standardized
TPM Loss Categories, root-cause tags, and team ownership directly inside SQLite.

Engineering highlights:
- Semantic deduplication: batches unique operator notes to minimize LLM token usage.
- Hybrid execution: supports live Google Gemini API ('AI_LLM') with deterministic
  bilingual NLP fallback ('Rule_Fallback') so the app always remains operational.
- Strict schema validation: enforces canonical TPM categories & responsible teams.
"""

import time
import json
import os
import re
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "oee_factory.db"

# Canonical TPM Loss Taxonomy & Default Team Ownership
TPM_TAXONOMY = {
    "Equipment Failure / Breakdown": "Maintenance",
    "Setup & Adjustment (SMED)": "Production",
    "Idling & Minor Stops": "Production",
    "Material / Logistics Shortage": "Internal Logistics",
    "Quality / Startup Defects": "Quality",
}

VALID_TEAMS = {"Maintenance", "Production", "Internal Logistics", "Quality"}

# Deterministic bilingual (EN/FR) rules for offline/no-key fallback
# Ordered carefully so quality defects or shortages are not misrouted by generic words
BILINGUAL_RULES = [
    (
        "Quality / Startup Defects",
        "Quality",
        [
           (r"rebut|reject(?!\s+chute)|scrap|cosmetic|défaut|defect", "Vision / Quality Reject Spike"),
            (r"soudure|weld|température|temperature", "Thermal Sealing Parameter Drift"),
            (r"alignment drift|caméra vision|vision check|qa check", "Vision Calibration / Alignment Drift"),
        ],
    ),
    (
        "Equipment Failure / Breakdown",
        "Maintenance",
        [
            (r"surchauffe|overheat|moteur|motor", "Conveyor Motor Overheating"),
            (r"actuator|pneumatic|clamp|vérin", "Pneumatic Actuator Jam"),
            (r"courroie|belt|rupture", "Drive Belt Failure"),
            (r"servo|fault|electrician|alarme|plc_alm", "Servo Drive / Electrical Fault"),
            (r"fuite|leak|air comprim|pression|pressure|vanne|valve", "Compressed Air / Valve Leak"),
            (r"maintenance|panne|broken|breakdown", "Mechanical Equipment Breakdown"),
        ],
    ),
    (
        "Material / Logistics Shortage",
        "Internal Logistics",
        [
            (r"cariste|approvisionnement|logistique|forklift", "Line-Side Film / Material Replenishment Delay"),
            (r"starved|warehouse|magasin|palettes|trays|manque cartons", "Packaging / Tray Starvation from Warehouse"),
            (r"raw material|not released|waiting for.*material|stockout", "QA Material Release / Supply Hold"),
        ],
    ),
    (
        "Setup & Adjustment (SMED)",
        "Production",
        [
            (r"changement de format|changement.*outillage|changeover|die swap", "SKU Format & Tooling Changeover"),
            (r"changement bobine|recalibration longueur|nouveau lot", "Film Reel Swap & Cut Calibration"),
            (r"setup|sku switch|réglage guides|centrage|torque wrench", "Post-Changeover Line Setup & Adjustment"),
        ],
    ),
    (
        "Idling & Minor Stops",
        "Production",
        [
            (r"bourrage|capteur|cellule|photoélectrique|sensor|false trigger", "Optical / Photoelectric Sensor Jam"),
            (r"label jam|étiquet|applicator", "Label Applicator Micro-Jam"),
            (r"mal orientée|bol vibrant|déblocage|feeder", "Vibratory Bowl Part Misorientation"),
            (r"micro-arrêt|micro stop|quick reset|reset manuel|poussière", "Recurring Station Micro-Stop"),
        ],
    ),
]


def _normalize_result(raw: dict, fallback_source: str = "AI_LLM") -> dict:
    """Validates and sanitizes any classification dict against canonical TPM taxonomy."""
    category = raw.get("tpm_category", "Idling & Minor Stops")
    if category not in TPM_TAXONOMY:
        # Soft match if LLM slightly rephrases category name
        lowered = str(category).lower()
        if "break" in lowered or "equip" in lowered or "fail" in lowered:
            category = "Equipment Failure / Breakdown"
        elif "setup" in lowered or "smed" in lowered or "change" in lowered:
            category = "Setup & Adjustment (SMED)"
        elif "mater" in lowered or "logist" in lowered or "starv" in lowered:
            category = "Material / Logistics Shortage"
        elif "qual" in lowered or "defect" in lowered or "scrap" in lowered or "startup" in lowered:
            category = "Quality / Startup Defects"
        else:
            category = "Idling & Minor Stops"

    team = raw.get("responsible_team", TPM_TAXONOMY[category])
    if team not in VALID_TEAMS:
        team = TPM_TAXONOMY[category]

    root_cause = str(raw.get("root_cause_tag", "Unclassified Stoppage")).strip()[:60]
    try:
        confidence = round(max(0.0, min(1.0, float(raw.get("ai_confidence", 0.85)))), 2)
    except (TypeError, ValueError):
        confidence = 0.85

    return {
        "tpm_category": category,
        "root_cause_tag": root_cause or "General Process Stop",
        "responsible_team": team,
        "ai_confidence": confidence,
        "classification_source": fallback_source,
    }


def classify_note_rule_based(operator_note: str, mes_raw_code: str = "UNCODED") -> dict:
    """Deterministic bilingual (EN/FR) NLP fallback classifier."""
    text = f"{operator_note or ''} {mes_raw_code or ''}".lower()

    for category, team, patterns in BILINGUAL_RULES:
        for regex, tag in patterns:
            if re.search(regex, text):
                # Higher confidence when note explicitly matches domain keywords
                conf = 0.91 if operator_note and len(operator_note.strip()) > 15 else 0.78
                return {
                    "tpm_category": category,
                    "root_cause_tag": tag,
                    "responsible_team": team,
                    "ai_confidence": conf,
                    "classification_source": "Rule_Fallback",
                }

    # Fallback on MES raw code if note text is ambiguous
    code = (mes_raw_code or "").upper()
    if "CHANGEOVER" in code:
        return _normalize_result(
            {
                "tpm_category": "Setup & Adjustment (SMED)",
                "root_cause_tag": "MES Coded Changeover",
                "responsible_team": "Production",
                "ai_confidence": 0.82,
            },
            fallback_source="Rule_Fallback",
        )
    if "PLC_ALM" in code:
        return _normalize_result(
            {
                "tpm_category": "Equipment Failure / Breakdown",
                "root_cause_tag": "PLC Hardware Alarm",
                "responsible_team": "Maintenance",
                "ai_confidence": 0.80,
            },
            fallback_source="Rule_Fallback",
        )

    return {
        "tpm_category": "Idling & Minor Stops",
        "root_cause_tag": "Unclassified Minor Interruption",
        "responsible_team": "Production",
        "ai_confidence": 0.62,
        "classification_source": "Rule_Fallback",
    }


def _call_gemini_json(prompt: str, api_key: str, model: str = "gemini-2.5-flash-lite") -> str:
    """Calls Google Gemini REST API with retry and model fallback on transient 503/429 errors."""
    candidate_models = list(dict.fromkeys([model, "gemini-2.5-flash", "gemini-flash-latest"]))
    last_error = None

    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    for model_id in candidate_models:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_id}:generateContent?key={api_key}"
        )
        for attempt in range(2):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=60) as response:
                    data = json.loads(response.read().decode("utf-8"))
                    return data["candidates"][0]["content"]["parts"][0]["text"]
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (429, 500, 503):
                    time.sleep(2 * (attempt + 1))
                    continue
                if exc.code == 404:
                    break
                raise
            except Exception as exc:
                last_error = exc
                time.sleep(1)

    raise RuntimeError(f"Gemini API call failed: {last_error}")


def classify_batch_with_gemini(
    unique_items: list[tuple[str, str]],
    api_key: str,
) -> dict[tuple[str, str], dict]:
    """Classifies a batch of unique (mes_raw_code, operator_note) pairs in a single LLM call."""
    indexed_inputs = [
        {"id": idx, "mes_raw_code": code, "operator_note": note}
        for idx, (code, note) in enumerate(unique_items)
    ]

    prompt = f"""
You are a Senior Operational Excellence (TPM / Lean Six Sigma) Engineer working in a bilingual (French/English) manufacturing plant in Switzerland.

Classify each shopfloor downtime log into EXACTLY ONE of these canonical TPM categories:
1. "Equipment Failure / Breakdown" (responsible_team: "Maintenance")
2. "Setup & Adjustment (SMED)" (responsible_team: "Production")
3. "Idling & Minor Stops" (responsible_team: "Production")
4. "Material / Logistics Shortage" (responsible_team: "Internal Logistics")
5. "Quality / Startup Defects" (responsible_team: "Quality")

Return ONLY a JSON array of objects, one per input item, with this exact schema:
[
  {{
    "id": <integer matching input id>,
    "tpm_category": "<exact canonical category>",
    "root_cause_tag": "<concise 3-5 word standardized English root-cause tag>",
    "responsible_team": "<Maintenance | Production | Internal Logistics | Quality>",
    "ai_confidence": <float between 0.50 and 0.99>
  }}
]

Input logs to classify:
{json.dumps(indexed_inputs, ensure_ascii=False)}
"""

    raw_text = _call_gemini_json(prompt, api_key=api_key)
    parsed = json.loads(raw_text)
    if isinstance(parsed, dict) and "results" in parsed:
        parsed = parsed["results"]

    results_map: dict[tuple[str, str], dict] = {}
    for entry in parsed:
        idx = entry.get("id")
        if isinstance(idx, int) and 0 <= idx < len(unique_items):
            key = unique_items[idx]
            results_map[key] = _normalize_result(entry, fallback_source="AI_LLM")

    # Fill any missing item safely using fallback
    for key in unique_items:
        if key not in results_map:
            results_map[key] = classify_note_rule_based(key[1], key[0])

    return results_map


def classify_single_note(
    operator_note: str,
    mes_raw_code: str = "UNCODED",
    api_key: str | None = None,
) -> dict:
    """Classifies a single live EN/FR operator note (used in the Streamlit Live Tester)."""
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if resolved_key:
        try:
            batch_result = classify_batch_with_gemini([(mes_raw_code, operator_note)], resolved_key)
            return batch_result[(mes_raw_code, operator_note)]
        except Exception:
            pass
    return classify_note_rule_based(operator_note, mes_raw_code)


def classify_database_events(
    db_path: Path = DEFAULT_DB_PATH,
    api_key: str | None = None,
    reclassify_all: bool = False,
) -> dict:
    """Reads pending downtime events from SQLite, classifies unique patterns, and writes back."""
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    where_clause = "" if reclassify_all else "WHERE classification_source = 'Pending' OR tpm_category = 'Unclassified'"
    rows = cursor.execute(
        f"SELECT event_id, mes_raw_code, operator_note FROM downtime_events {where_clause}"
    ).fetchall()

    if not rows:
        conn.close()
        return {"events_processed": 0, "unique_patterns": 0, "mode": "Already_Classified"}

    # Deduplicate (mes_raw_code, operator_note) to minimize LLM cost & latency
    unique_pairs = sorted({(code, note or "") for _, code, note in rows})

    mode_used = "Rule_Fallback"
    error_note = None
    classification_map: dict[tuple[str, str], dict] = {}

    if resolved_key:
        try:
            # Process in safe chunks of 30 unique notes per API request
            chunk_size = 30
            for start in range(0, len(unique_pairs), chunk_size):
                chunk = unique_pairs[start : start + chunk_size]
                classification_map.update(classify_batch_with_gemini(chunk, resolved_key))
            mode_used = "AI_LLM"
        except Exception as exc:
            error_note = str(exc)
            classification_map = {
                pair: classify_note_rule_based(pair[1], pair[0]) for pair in unique_pairs
            }
    else:
        classification_map = {
            pair: classify_note_rule_based(pair[1], pair[0]) for pair in unique_pairs
        }

    # Bulk update SQLite database
    updates = []
    for event_id, code, note in rows:
        res = classification_map[(code, note or "")]
        updates.append(
            (
                res["tpm_category"],
                res["root_cause_tag"],
                res["responsible_team"],
                res["ai_confidence"],
                res["classification_source"],
                event_id,
            )
        )

    cursor.executemany(
        """
        UPDATE downtime_events
        SET tpm_category = ?,
            root_cause_tag = ?,
            responsible_team = ?,
            ai_confidence = ?,
            classification_source = ?
        WHERE event_id = ?
        """,
        updates,
    )
    conn.commit()
    conn.close()

    dedup_savings_pct = round(100.0 * (1.0 - len(unique_pairs) / len(rows)), 1)
    return {
        "events_processed": len(rows),
        "unique_patterns": len(unique_pairs),
        "api_call_reduction_pct": dedup_savings_pct,
        "mode": mode_used,
        "fallback_reason": error_note,
    }


def generate_shift_handover_brief(
    db_path: Path = DEFAULT_DB_PATH,
    shift_id: int | None = None,
    api_key: str | None = None,
) -> str:
    """Generates a concise supervisor handover briefing for a specific (or latest) shift."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    if shift_id is None:
        shift_row = cursor.execute(
            """
            SELECT shift_id, shift_date, shift_name, supervisor_name, planned_time_min, line_cost_per_hour_chf
            FROM shifts
            ORDER BY shift_date DESC, shift_id DESC
            LIMIT 1
            """
        ).fetchone()
    else:
        shift_row = cursor.execute(
            """
            SELECT shift_id, shift_date, shift_name, supervisor_name, planned_time_min, line_cost_per_hour_chf
            FROM shifts
            WHERE shift_id = ?
            """,
            (shift_id,),
        ).fetchone()

    if not shift_row:
        conn.close()
        return "No shift data found in database."

    sid, sdate, sname, supervisor, planned_min, hourly_cost = shift_row

    run_stats = cursor.execute(
        """
        SELECT
            SUM(actual_operating_time_min),
            SUM(total_units_produced),
            SUM(good_units),
            SUM(scrap_units)
        FROM production_runs
        WHERE shift_id = ?
        """,
        (sid,),
    ).fetchone()

    events = cursor.execute(
        """
        SELECT st.station_code, st.station_name, e.duration_min, e.tpm_category,
               e.root_cause_tag, e.responsible_team, e.operator_note
        FROM downtime_events e
        JOIN stations st ON e.station_id = st.station_id
        WHERE e.shift_id = ?
        ORDER BY e.duration_min DESC
        """,
        (sid,),
    ).fetchall()
    conn.close()

    op_min, total_u, good_u, scrap_u = run_stats
    total_down = round(planned_min - op_min, 1)
    avail_pct = round(100.0 * op_min / planned_min, 1)
    qual_pct = round(100.0 * good_u / total_u, 1) if total_u else 0.0
    down_cost = round((total_down / 60.0) * hourly_cost, 0)

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if resolved_key:
        try:
            events_payload = [
                {
                    "station": f"{e[0]} ({e[1]})",
                    "duration_min": e[2],
                    "tpm_category": e[3],
                    "root_cause": e[4],
                    "team": e[5],
                    "raw_note": e[6],
                }
                for e in events
            ]
            prompt = f"""
Write a sharp, actionable 4-bullet Shift Handover Brief in English for the incoming Production Supervisor.
Return JSON: {{"brief_markdown": "<markdown text>"}}

Shift metadata:
- Date & Shift: {sdate} | {sname} (Supervisor: {supervisor})
- Availability: {avail_pct}% | Quality: {qual_pct}% | Total Downtime: {total_down} min (~CHF {down_cost:,.0f})
- Good Units: {good_u:,} | Scrap: {scrap_u:,}
- Classified Downtime Events: {json.dumps(events_payload, ensure_ascii=False)}
"""
            raw = _call_gemini_json(prompt, api_key=resolved_key)
            return json.loads(raw)["brief_markdown"]
        except Exception:
            pass

    # Deterministic executive brief when running without an API key
    top_event = events[0] if events else None
    lines = [
        f"**Shift Handover Summary — {sdate} ({sname} Shift | Outgoing: {supervisor})**",
        f"- **Performance Snapshot:** Availability **{avail_pct}%**, Quality **{qual_pct}%** ({good_u:,} good units, {scrap_u:,} scrap). Total unplanned stop time: **{total_down} min** (~CHF {down_cost:,.0f} overhead loss).",
    ]
    if top_event:
        lines.append(
            f"- **Primary Bottleneck Event:** **{top_event[0]} ({top_event[1]})** lost **{top_event[2]} min** due to *{top_event[4]}* ({top_event[3]}). Owner: **{top_event[5]}**."
        )
    if len(events) > 1:
        second = events[1]
        lines.append(
            f"- **Secondary Watchpoint:** Monitor **{second[0]}** (*{second[4]}*, {second[2]} min) — escalate to **{second[5]}** if recurrence exceeds 2 stops in the first hour."
        )
    lines.append(
        "- **Incoming Shift Action:** Run a 5-minute Tier-1 huddle verifying changeover readiness and sensor cleanliness on the final station before ramp-up."
    )
    return "\n".join(lines)


def print_tpm_audit_report(db_path: Path = DEFAULT_DB_PATH) -> None:
    """Executes Query 4 from oee_analytics.sql to verify the classified TPM Loss Tree."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    rows = cursor.execute(
        """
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
        """
    ).fetchall()
    conn.close()

    print("\n--- TPM LOSS TREE SUMMARY (SQL AUDIT AFTER CLASSIFICATION) ---")
    print(f"{'TPM Category':<32} {'Team':<20} {'Events':>6} {'Hours':>7} {'Loss (CHF)':>12} {'Conf':>6}")
    print("-" * 89)
    for cat, team, cnt, hrs, chf, conf in rows:
        print(f"{cat:<32} {team:<20} {cnt:>6} {hrs:>7.1f} {chf:>12,.0f} {conf:>6.2f}")


if __name__ == "__main__":
    stats = classify_database_events(reclassify_all=True)
    print("AI Shift Copilot Classification Complete:")
    for k, v in stats.items():
        if v is not None:
            print(f"  - {k}: {v}")

    print_tpm_audit_report()
    print("\n--- SAMPLE SHIFT HANDOVER BRIEF ---")
    print(generate_shift_handover_brief())
