from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import pandas as pd
import random as rnd
import uuid
import os
import io
import re
import math
import time
import traceback
import zipfile
import numpy as np
from werkzeug.utils import secure_filename
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def _safe_download_token(raw):
    if not raw or not isinstance(raw, str):
        return None
    t = "".join(c for c in raw if c in "0123456789abcdef")
    if len(t) < 32:
        return None
    return t[:128]


def _zip_path_for_token(token):
    return os.path.join(app.config["UPLOAD_FOLDER"], f"timetables_{token}.zip")


def _pdf_path_for_token(token):
    return os.path.join(app.config["UPLOAD_FOLDER"], f"analytics_{token}.pdf")

def _env_truthy(key: str) -> bool:
    return os.environ.get(key, "").strip().lower() in ("1", "true", "yes", "on")


# --- Timetable speed vs accuracy (single run; default is fast) ---
# TIMETABLE_POPULATION=1 (default): one random build + repair pass(es). Repair fills most gaps without
#   paying for a second full initialize (which roughly multiplies runtime by population size).
# TIMETABLE_POPULATION=2|3: try multiple seeds and keep the best by assigned hours (much slower).
# TIMETABLE_THOROUGH=1: higher init retries for theory / TUT / labs when you refuse multi-population.
# TIMETABLE_INIT_MAX_ATTEMPTS=<int>: override per-theory-hour init cap (default scales from thorough flag).
# TIMETABLE_TARGET_ACCURACY=<0-100>: if below this, run extra boost trials (default 92).
# TIMETABLE_BOOST_TRIALS=<int>: extra independent seeds when under target (default 3).
WEB_SCHEDULE_POPULATION = int(os.environ.get("TIMETABLE_POPULATION", "5"))

if os.environ.get("TIMETABLE_INIT_MAX_ATTEMPTS"):
    THEORY_INIT_MAX_ATTEMPTS = max(400, int(os.environ["TIMETABLE_INIT_MAX_ATTEMPTS"]))
elif _env_truthy("TIMETABLE_THOROUGH"):
    THEORY_INIT_MAX_ATTEMPTS = 8000
else:
    THEORY_INIT_MAX_ATTEMPTS = 2500

TUT_RANDOM_ATTEMPTS = 1500 if _env_truthy("TIMETABLE_THOROUGH") else 600
LAB_RANDOM_ATTEMPTS = 1200 if _env_truthy("TIMETABLE_THOROUGH") else 600


def estimate_generation_time(filepath, original_filename=""):
    """
    Heuristic ETA for /generate_timetable (not including network).
    Calibrated for typical academic workbooks; refines from row counts when possible.
    """
    pop = max(1, min(WEB_SCHEDULE_POPULATION, 8))
    name_l = (original_filename or "").lower()

    fallback = {"min_seconds": 40, "max_seconds": 240, "note": "typical workbook"}
    if "even_sem" in name_l:
        fallback = {"min_seconds": 45, "max_seconds": 300, "note": "even-semester file (heuristic)"}

    try:
        df_c = pd.read_excel(filepath, sheet_name="Courses")
        df_s = pd.read_excel(filepath, sheet_name="Sections")
        n_courses = len(df_c)
        n_sections = len(df_s)
        total_hours = 0
        if "Hours" in df_c.columns:
            total_hours = int(pd.to_numeric(df_c["Hours"], errors="coerce").fillna(0).sum())
        else:
            total_hours = n_courses * 3

        # Base + per entity + rough cost of placing all hours (scheduler is O-heavy)
        base = 12
        mid = base + n_courses * 2.2 + n_sections * 3.5 + max(0, total_hours) * 0.45
        mid *= 1.0 + (pop - 1) * 0.52
        lo = max(25, int(mid * 0.5))
        hi = max(lo + 20, int(mid * 1.75))
        hi = min(hi, 720)

        note = f"{n_courses} courses, {n_sections} sections, ~{total_hours} contact hrs"
        if "even_sem" in name_l:
            note += " · even-semester preset"

        return {
            "min_seconds": lo,
            "max_seconds": hi,
            "note": note,
            "n_courses": n_courses,
            "n_sections": n_sections,
            "schedules_tried": pop,
        }
    except Exception:
        lo, hi = fallback["min_seconds"], fallback["max_seconds"]
        return {
            "min_seconds": lo,
            "max_seconds": hi,
            "note": fallback["note"],
            "schedules_tried": pop,
        }




def is_course_elective(course):
    try:
        return "(ELEC)" in course.getName().upper() or "(ELEC)" in course.getId().upper()
    except:
        return False

def get_elective_year_prefix(course):
    """Return the year prefix (e.g. '3') from a section like '3_1'."""
    sid = course.getSection().getId()
    m = re.match(r'^(\d+)', sid)
    if m:
        return m.group(1)
    return sid.split('_')[0].split('-')[0]

def get_elective_base_name(course):
    """
    Strip trailing section/batch suffixes and normalise whitespace so that
    'ADSA(ELEC)', 'ADSA (ELEC)', 'adsa(elec)' all map to the same key.
    Uses the course Name first, falls back to ID.
    """
    raw = (course.getName() or course.getId() or "").strip()
    # normalise spacing around parentheses and uppercase
    normalised = re.sub(r'\s*\(', '(', raw).upper()
    return normalised

def get_elective_theory_group_key(course):
    """
    Theory group key: year_prefix.
    All sections and all elective subjects for the same year share a slot (parallel).
    e.g. ADSA(ELEC) and HMI(ELEC) for 3_1 and 3_2 -> same slot.
    """
    return get_elective_year_prefix(course)

def get_elective_lab_group_key(course):
    """
    Lab group key: (year_prefix, base_subject_name).
    Labs for the same elective subject across all sections of the same year
    are scheduled in parallel (same slot, different rooms).
    e.g. ADSA(ELEC) Lab for 3_1 and 3_2 → key ('3', 'ADSA(ELEC)')
    """
    return (get_elective_year_prefix(course), get_elective_base_name(course))

def sanitize_for_json(obj):
    """Avoid jsonify failures on NaN/Inf and normalize odd numeric types."""
    if obj is None:
        return None
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, set):
        return [sanitize_for_json(v) for v in sorted(obj, key=str)]
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    try:
        return int(obj)
    except Exception:
        pass
    try:
        x = float(obj)
        if math.isnan(x) or math.isinf(x):
            return None
        return x
    except Exception:
        return str(obj)

# Copy all your classes from withpdf.py
FIXED_SLOTS = [     
    ("M1", "08:00", 0),  ("M2", "09:00", 1),  ("M3", "10:00", 2),  ("M4", "11:00", 3),("M5", "12:00", 4),  
    ("M6", "13:00", 5),  ("M7", "14:00", 6),  ("M8", "15:00", 7), ("M9", "16:00", 8),("M10", "17:00", 9),
    ("T1", "08:00", 10), ("T2", "09:00", 11), ("T3", "10:00", 12), ("T4", "11:00", 13),("T5", "12:00", 14), 
    ("T6", "13:00", 15), ("T7", "14:00", 16), ("T8", "15:00", 17),("T9", "16:00", 18), ("T10", "17:00", 19),
    ("W1", "08:00", 20), ("W2", "09:00", 21), ("W3", "10:00", 22), ("W4", "11:00", 23),
    ("W5", "12:00", 24), ("W6", "13:00", 25), ("W7", "14:00", 26), ("W8", "15:00", 27),
    ("W9", "16:00", 28), ("W10", "17:00", 29),
    ("Th1", "08:00", 30), ("Th2", "09:00", 31), ("Th3", "10:00", 32), ("Th4", "11:00", 33),
    ("Th5", "12:00", 34), ("Th6", "13:00", 35), ("Th7", "14:00", 36), ("Th8", "15:00", 37),
    ("Th9", "16:00", 38), ("Th10", "17:00", 39),
    ("F1", "08:00", 40), ("F2", "09:00", 41), ("F3", "10:00", 42), ("F4", "11:00", 43),
    ("F5", "12:00", 44), ("F6", "13:00", 45), ("F7", "14:00", 46), ("F8", "15:00", 47),
    ("F9", "16:00", 48), ("F10", "17:00", 49)
]

def parse_time_input(time_str):
    time_str = time_str.lower().strip()
    is_pm = 'pm' in time_str
    is_am = 'am' in time_str
    time_str = time_str.replace('am', '').replace('pm', '').strip()
    if ':' in time_str:
        hour, minute = time_str.split(':')
        hour = int(hour); minute = int(minute)
    else:
        hour = int(time_str); minute = 0
    if is_pm and hour != 12: hour += 12
    elif is_am and hour == 12: hour = 0
    return f"{hour:02d}:{minute:02d}"

def parse_fixed_slot_input(input_str):
    try:
        day_part, time_part = input_str.split('(')
        day = day_part.strip().lower()
        time_range = time_part.replace(')', '').strip()
        day_map = {
            'monday': 'M', 'tuesday': 'T', 'wednesday': 'W',
            'thursday': 'Th', 'friday': 'F', 'saturday': 'S'
        }
        if day not in day_map:
            return []
        day_prefix = day_map[day]
        start_time_str, end_time_str = time_range.split('-')
        start_time = parse_time_input(start_time_str)
        end_time = parse_time_input(end_time_str)
        blocked_slots = []
        for slot_id, slot_time, _ in FIXED_SLOTS:
            if slot_id[:-1] == day_prefix and start_time <= slot_time < end_time:
                blocked_slots.append(slot_id)
        return blocked_slots
    except Exception as e:
        return []

def room_day_prefix(room):
    day_map = {'Mon': 'M', 'Tue': 'T', 'Wed': 'W', 'Thurs': 'Th', 'Fri': 'F'}
    return tuple(day_map[day] for day in room.getAvailableDays())


DAY_PREFIX_MAP = {
    'monday': 'M',
    'tuesday': 'T',
    'wednesday': 'W',
    'thursday': 'Th',
    'friday': 'F',
}


def get_day_prefix(slot_id):
    if slot_id.startswith("Th"):
        return "Th"
    return slot_id[0]


def normalize_instructor_id(raw_value):
    if pd.isna(raw_value):
        return ""
    if isinstance(raw_value, (int, float)):
        return f"I{int(raw_value)}"
    text = str(raw_value).strip()
    if text.isdigit():
        return f"I{text}"
    return text


def day_token_to_prefix(token):
    t = str(token).strip().lower().rstrip(".")
    if not t or t == "nan":
        return None
    aliases = {
        "monday": "M", "mon": "M",
        "tuesday": "T", "tue": "T", "tues": "T",
        "wednesday": "W", "wed": "W",
        "thursday": "Th", "thurs": "Th", "thu": "Th", "thur": "Th",
        "friday": "F", "fri": "F",
    }
    return aliases.get(t)


def _find_instructor_id_and_fixedday_columns(df):
    lowered = {str(c).strip().lower(): c for c in df.columns}
    id_col = None
    if "id" in lowered:
        id_col = lowered["id"]
    else:
        for k, c in lowered.items():
            if "instructor" in k and "id" in k:
                id_col = c
                break
    fixed_col = None
    for k, c in lowered.items():
        kn = k.replace(" ", "")
        if kn == "fixedday" or ("fixed" in k and "day" in k):
            fixed_col = c
            break
    return id_col, fixed_col


def parse_instructor_fixed_days_from_sheet1(excel_path):
    """
    Read Sheet 1 (first tab, index 0). If FixedDay / ID columns are missing,
    fall back to the 'Instructors' sheet. Each instructor's FixedDay lists
    weekdays they must NOT be scheduled (same semantics as visiting off-days).
    """
    excluded = {}
    try:
        xls = pd.ExcelFile(excel_path)
        if not xls.sheet_names:
            return excluded
        sheets_to_try = [0]
        if "Instructors" in xls.sheet_names and xls.sheet_names[0] != "Instructors":
            sheets_to_try.append("Instructors")

        for sheet in sheets_to_try:
            try:
                df = pd.read_excel(excel_path, sheet_name=sheet)
            except Exception:
                continue
            if df is None or df.empty:
                continue
            id_col, fixed_col = _find_instructor_id_and_fixedday_columns(df)
            if not id_col or not fixed_col:
                continue
            for _, row in df.iterrows():
                inst_id = normalize_instructor_id(row.get(id_col))
                if not inst_id:
                    continue
                raw = row.get(fixed_col)
                if pd.isna(raw):
                    continue
                s = str(raw).strip()
                if not s or s.lower() == "nan":
                    continue
                prefixes = set()
                for part in re.split(r"[,;/]", s):
                    p = day_token_to_prefix(part)
                    if p:
                        prefixes.add(p)
                if prefixes:
                    excluded.setdefault(inst_id, set()).update(prefixes)
            if excluded:
                break
    except Exception:
        return excluded
    return excluded


def compute_schedule_analytics(schedule, data):
    day_order = ["M", "T", "W", "Th", "F"]
    day_labels = {"M": "Mon", "T": "Tue", "W": "Wed", "Th": "Thu", "F": "Fri"}
    classes = schedule.getClasses()

    room_hours = defaultdict(int)
    lab_hours = defaultdict(int)
    faculty_day_hours = defaultdict(lambda: defaultdict(int))
    section_day_hours = defaultdict(lambda: defaultdict(int))
    class_type_counts = defaultdict(int)
    total_assigned_hours = 0
    assigned_by_course = defaultdict(int)
    # For labs, avoid double-counting mirrored B1/B2 rows at same slot for same course+section.
    counted_lab_course_slot = set()
    total_classes = len(classes)
    unassigned_classes = 0

    for cls in classes:
        slots_obj = cls.getSlot()
        if slots_obj is None:
            unassigned_classes += 1
            continue
        slots = slots_obj if isinstance(slots_obj, tuple) else (slots_obj,)
        slot_count = len(slots)
        total_assigned_hours += slot_count
        class_type_counts[cls.getCourse().getCourseType()] += slot_count
        ctype = cls.getCourse().getCourseType()
        base_sec = re.sub(r" \(B[12]\)$", "", cls.getSection().getId())
        ckey = (cls.getCourse().getId(), base_sec, ctype)
        if ctype == "L":
            base_sec = re.sub(r" \(B[12]\)$", "", cls.getSection().getId())
            slot_key = tuple(sorted(s.getId() for s in slots))
            dedupe_key = (cls.getCourse().getId(), base_sec, slot_key)
            if dedupe_key not in counted_lab_course_slot:
                counted_lab_course_slot.add(dedupe_key)
                assigned_by_course[ckey] += slot_count
        else:
            assigned_by_course[ckey] += slot_count

        room_id = cls.getClassroom().getId()
        if cls.getCourse().getCourseType() == "L":
            lab_hours[room_id] += slot_count
        else:
            room_hours[room_id] += slot_count

        inst_name = cls.getInstructor().getName()
        sec_name = cls.getSection().getId()
        for s in slots:
            day = get_day_prefix(s.getId())
            faculty_day_hours[inst_name][day] += 1
            section_day_hours[sec_name][day] += 1

    total_required_hours = 0
    required_by_type = defaultdict(int)
    # Use raw input-sheet required hours (all sections) for analytics accuracy/missing-hour math.
    if hasattr(data, "getRequiredSlotHoursRaw"):
        try:
            total_required_hours = max(0, int(data.getRequiredSlotHoursRaw()))
            required_by_type.update(data.getRequiredByTypeRaw() or {})
        except Exception:
            total_required_hours = 0
    if total_required_hours == 0:
        for course in data.getCourses():
            ctype = course.getCourseType()
            req = max(0, int(course.getHoursPerWeek()))
            total_required_hours += req
            required_by_type[ctype] += req

    assigned_by_type = defaultdict(int, class_type_counts)

    # Build required-hours map per (course, section, type) from raw input.
    required_by_course = {}
    if hasattr(data, "getRequiredByCourseRaw"):
        try:
            required_by_course = data.getRequiredByCourseRaw() or {}
        except Exception:
            required_by_course = {}
    if not required_by_course:
        for course in data.getCourses():
            k = (course.getId(), course.getSection().getId(), course.getCourseType())
            required_by_course[k] = required_by_course.get(k, 0) + max(0, int(course.getHoursPerWeek()))

    # Prevent overscheduled courses from hiding shortages in other courses.
    effective_assigned_hours = 0
    for key, req in required_by_course.items():
        effective_assigned_hours += min(int(req), int(assigned_by_course.get(key, 0)))

    # Accuracy = assigned slot hours / required slot hours.
    accuracy = 0.0
    if total_required_hours > 0:
        accuracy = min(100.0, (effective_assigned_hours / total_required_hours) * 100.0)

    # Per-section Mon-Fri hours for UI filtering.
    # Labs are stored under "Section (B1)/(B2)" in the schedule, so we aggregate them
    # under the base section id (e.g. "CSE-A") for the dropdown.
    section_daily_load_by_section = defaultdict(lambda: [0, 0, 0, 0, 0])
    for sec_id, day_map in section_day_hours.items():
        base_id = re.sub(r" \(B[12]\)$", "", sec_id)
        vals = section_daily_load_by_section[base_id]
        for i, d in enumerate(day_order):
            vals[i] += day_map.get(d, 0)

    return {
        "accuracy_percent": round(accuracy, 2),
        "assignment": {
            "total_classes": total_classes,
            "unassigned_classes": unassigned_classes,
            "required_slot_hours": total_required_hours,
            "assigned_slot_hours": effective_assigned_hours,
            "missing_slot_hours": max(0, total_required_hours - effective_assigned_hours),
            "required_by_type": dict(required_by_type),
            "assigned_by_type": dict(assigned_by_type),
        },
        "utilization": {
            "classrooms": {
                "labels": list(room_hours.keys()),
                "values": [room_hours[k] for k in room_hours.keys()],
            },
            "labs": {
                "labels": list(lab_hours.keys()),
                "values": [lab_hours[k] for k in lab_hours.keys()],
            },
        },
        "faculty_daily_load": {
            "days": [day_labels[d] for d in day_order],
            "faculty": [
                {
                    "name": name,
                    "loads": [faculty_day_hours[name].get(d, 0) for d in day_order]
                }
                for name in faculty_day_hours.keys()
            ],
        },
        "class_type_distribution": {
            "labels": list(class_type_counts.keys()),
            "values": [class_type_counts[k] for k in class_type_counts.keys()],
        },
        "section_daily_load": {
            "days": [day_labels[d] for d in day_order],
            "values": [
                sum(section_day_hours[s].get(d, 0) for s in section_day_hours.keys())
                for d in day_order
            ],
        },
        # Per-section Mon-Fri hours for UI filtering.
        # Computed earlier as `section_daily_load_by_section` and includes labs aggregated
        # under the base section id (e.g. "CSE-A").
        "section_daily_load_by_section": {k: v for k, v in section_daily_load_by_section.items()},
    }


def build_analytics_pdf(schedule, data):
    analytics = compute_schedule_analytics(schedule, data)
    buf = io.BytesIO()
    assn = analytics.get("assignment", {})
    palette = [
        "#2563eb",  # blue
        "#0ea5e9",  # sky
        "#14b8a6",  # teal
        "#22c55e",  # green
        "#f59e0b",  # amber
        "#f97316",  # orange
        "#8b5cf6",  # violet
        "#ec4899",  # pink
    ]
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.5, 11))
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(0.5, 0.92, "Timetable Analytics Report", ha="center", fontsize=18, fontweight="bold")
        summary_lines = [
            f"Accuracy score: {analytics.get('accuracy_percent', 0)}%",
            f"Required slot hours: {assn.get('required_slot_hours', 0)}",
            f"Assigned slot hours: {assn.get('assigned_slot_hours', 0)}",
            f"Missing slot hours: {assn.get('missing_slot_hours', 0)}",
            f"Total classes: {assn.get('total_classes', 0)}",
            f"Unassigned classes: {assn.get('unassigned_classes', 0)}",
        ]
        ax.text(0.08, 0.78, "\n".join(summary_lines), fontsize=12, va="top")
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        util = analytics.get("utilization", {})
        cu = util.get("classrooms", {"labels": [], "values": []})
        if cu.get("labels"):
            fig, ax = plt.subplots(figsize=(8.5, 6))
            colors = [palette[i % len(palette)] for i in range(len(cu["labels"]))]
            ax.bar(cu["labels"], cu["values"], color=colors)
            ax.set_title("Classroom utilization (hours)")
            ax.set_ylabel("Hours")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        lu = util.get("labs", {"labels": [], "values": []})
        if lu.get("labels"):
            fig, ax = plt.subplots(figsize=(8.5, 6))
            colors = [palette[(i + 2) % len(palette)] for i in range(len(lu["labels"]))]
            ax.bar(lu["labels"], lu["values"], color=colors)
            ax.set_title("Lab utilization (hours)")
            ax.set_ylabel("Hours")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(axis="y", alpha=0.25)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        fd = analytics.get("faculty_daily_load", {})
        fac_list = fd.get("faculty") or []
        days = fd.get("days") or []
        if fac_list and days:
            fig, ax = plt.subplots(figsize=(8.5, 6))
            for idx, f in enumerate(fac_list[:12]):
                ax.plot(
                    days,
                    f.get("loads", []),
                    marker="o",
                    label=(f.get("name") or "")[:28],
                    color=palette[idx % len(palette)],
                    linewidth=2,
                )
            ax.set_title("Faculty daily load (hours, up to 12 faculty)")
            ax.set_ylabel("Hours")
            ax.legend(fontsize=7, loc="upper left", ncol=2, frameon=False)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        ct = analytics.get("class_type_distribution", {})
        if ct.get("labels"):
            fig, ax = plt.subplots(figsize=(7, 7))
            colors = [palette[i % len(palette)] for i in range(len(ct["labels"]))]
            ax.pie(
                ct["values"],
                labels=ct["labels"],
                autopct="%1.1f%%",
                startangle=90,
                colors=colors,
                wedgeprops={"edgecolor": "white", "linewidth": 1.0},
            )
            ax.set_title("Scheduled hours by course type")
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

        sd = analytics.get("section_daily_load", {})
        # Section-wise daily chart in PDF (top sections for readability).
        sd_by_sec = analytics.get("section_daily_load_by_section", {}) or {}
        if sd_by_sec:
            section_ids = sorted(sd_by_sec.keys())[:8]
            days = sd.get("days", []) or ["Mon", "Tue", "Wed", "Thu", "Fri"]
            x = np.arange(len(days))
            width = 0.8 / max(1, len(section_ids))

            fig, ax = plt.subplots(figsize=(11, 6))
            for idx, sec_id in enumerate(section_ids):
                vals = sd_by_sec.get(sec_id, [0, 0, 0, 0, 0])
                vals = (vals + [0, 0, 0, 0, 0])[: len(days)]
                offset = (idx - (len(section_ids) - 1) / 2.0) * width
                ax.bar(
                    x + offset,
                    vals,
                    width=width,
                    label=sec_id,
                    color=palette[idx % len(palette)],
                    alpha=0.95,
                )

            ax.set_xticks(x)
            ax.set_xticklabels(days)
            ax.set_title("Section-wise daily load (hours, top 8 sections)")
            ax.set_ylabel("Hours")
            ax.grid(axis="y", alpha=0.25)
            ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
            fig.tight_layout()
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)

    buf.seek(0)
    return buf


def _slot_object_by_id(data, slot_id):
    for s in data.getSlots():
        if s.getId() == slot_id:
            return s
    return None


def _class_slot_id_set(cls):
    sl = cls.getSlot()
    if sl is None:
        return set()
    seq = sl if isinstance(sl, tuple) else (sl,)
    return {s.getId() for s in seq}


def _strip_schedule_conflicts_with_manual(classes_list, manual_cls):
    """Remove auto-generated classes that overlap the manual slot for same section, instructor, or room."""
    keep = []
    m_ids = _class_slot_id_set(manual_cls)
    m_sec = manual_cls.getSection().getId()
    m_inst = manual_cls.getInstructor().getId()
    m_room = manual_cls.getClassroom().getId() if manual_cls.getClassroom() else None
    for c in classes_list:
        if c is manual_cls:
            keep.append(c)
            continue
        if not (_class_slot_id_set(c) & m_ids):
            keep.append(c)
            continue
        if (
            c.getSection().getId() == m_sec
            or c.getInstructor().getId() == m_inst
            or (m_room and c.getClassroom() and c.getClassroom().getId() == m_room)
        ):
            continue
        keep.append(c)
    classes_list[:] = keep


def inject_manual_allocation_classes(schedule, data, manual_allocations_data):
    """
    Append timetable rows for pre-assigned lectures so they appear in UI + Excel exports.
    Hour subtraction is already applied in ModifiedInput; this only adds visible slots.
    """
    if not manual_allocations_data:
        return
    instructor_map = {i.getId(): i for i in data.getInstructors()}
    courses_by_key = {(c.getId(), c.getSection().getId()): c for c in data.getCourses()}
    section_objs = {s.getId(): s for s in data.getSections()}
    classes_list = schedule.getClasses()
    next_id = max((c.getId() for c in classes_list), default=-1) + 1

    for item in manual_allocations_data:
        course_id = str(item.get('course_id', '')).strip()
        section_id = str(item.get('section_id', '')).strip()
        raw_inst = str(item.get('instructor_id', '')).strip()
        inst_id = normalize_instructor_id(raw_inst) or raw_inst
        day = str(item.get('day', '')).strip().lower()
        time_range = str(item.get('time_range', '')).strip()
        if not course_id or not section_id or not inst_id or not day or not time_range:
            continue
        course = courses_by_key.get((course_id, section_id))
        instructor = instructor_map.get(inst_id)
        if not course or not instructor:
            continue
        slot_ids = parse_fixed_slot_input(f"{day} ({time_range})")
        slot_objs = [_slot_object_by_id(data, sid) for sid in slot_ids]
        slot_objs = [s for s in slot_objs if s is not None]
        if not slot_objs:
            continue
        if len(slot_objs) == 1:
            slot_val = slot_objs[0]
        else:
            slot_val = tuple(slot_objs)

        day_prefix = get_day_prefix(slot_objs[0].getId())
        occupied_rooms_at_slot = {
            c.getClassroom().getId()
            for c in classes_list
            if c.getClassroom() is not None and c.getSlot() is not None
            and any(s.getId() in [so.getId() for so in slot_objs]
                    for s in (c.getSlot() if isinstance(c.getSlot(), tuple) else [c.getSlot()]))
        }
        all_rooms = data.getClassrooms() + data.getLabRooms()
        rooms = [r for r in all_rooms if day_prefix in room_day_prefix(r) and r.getId() not in occupied_rooms_at_slot]
        if not rooms:
            rooms = [r for r in all_rooms if day_prefix in room_day_prefix(r)]
        room = rnd.choice(rooms) if rooms else (all_rooms[0] if all_rooms else None)
        if room is None:
            continue

        sec = section_objs.get(section_id) or Section(section_id)
        cls = Class(next_id, course)
        cls.setInstructor(instructor)
        cls.setSection(sec)
        cls.setSlot(slot_val)
        cls.setClassroom(room)
        cls._manual_fixed = True
        classes_list.append(cls)
        _strip_schedule_conflicts_with_manual(classes_list, cls)
        next_id += 1

    schedule.numClashes = schedule.calculateClashes()
    schedule.fitness = schedule.calculateFitness()


def _longest_streak(indices):
    """Return the length of the longest run of consecutive integers in a sorted list."""
    if not indices:
        return 0
    best = cur = 1
    for a, b in zip(indices, indices[1:]):
        if b - a == 1:
            cur += 1
            best = max(best, cur)
        else:
            cur = 1
    return best


def is_slot_assignable(
    classes,
    sid,
    instructor_id,
    slot,
    max_section_daily=8,
    max_faculty_daily=5,
    relaxed=False,
    eased_caps=False,
):
    """
    Constraints:
      - Section : max 8 h/day student load (hard).
      - Faculty : max 5 h/day load; eased = 6. Preferred 4-5 h/day.
      - Break   : gap between any two classes <= 1 slot (when not relaxed).
      - Streak  : max 4 consecutive teaching hours (eased = 5); absolute hard cap.
      - Window  : faculty first-to-last class span <= 7 slots (8 h); eased = 8.
    """
    slot_id = slot.getId()
    day_prefix = get_day_prefix(slot_id)

    ms = max_section_daily
    mf = max_faculty_daily
    if eased_caps:
        ms = min(ms + 1, 9)
        mf = min(mf + 1, 6)

    section_ids = {sid, f"{sid} (B1)", f"{sid} (B2)"}
    sec_day_indices = sorted(
        s.getIndex()
        for cls in classes
        if cls.getSlot() is not None
        for s in (cls.getSlot() if isinstance(cls.getSlot(), tuple) else [cls.getSlot()])
        if cls.getSection().getId() in section_ids and get_day_prefix(s.getId()) == day_prefix
    )
    fac_day_indices = sorted(
        s.getIndex()
        for cls in classes
        if cls.getSlot() is not None
        for s in (cls.getSlot() if isinstance(cls.getSlot(), tuple) else [cls.getSlot()])
        if cls.getInstructor().getId() == instructor_id and get_day_prefix(s.getId()) == day_prefix
    )

    # Hard daily caps
    if len(sec_day_indices) >= ms:
        return False
    if len(fac_day_indices) >= mf:
        return False

    new_sec = sorted(sec_day_indices + [slot.getIndex()])
    new_fac = sorted(fac_day_indices + [slot.getIndex()])

    # No large gap between classes (break <= 1 hour = at most 1 free slot = gap of 2 indices)
    # Gap of 2 means exactly 1 slot between = 1 hour break (allowed).
    # Gap of 3+ means 2+ slots between = 2+ hour break (blocked).
    if not relaxed:
        if any((b - a) > 2 for a, b in zip(new_sec, new_sec[1:])):
            return False
        if any((b - a) > 2 for a, b in zip(new_fac, new_fac[1:])):
            return False

    # Max consecutive teaching streak: 4 h (eased = 5)
    max_streak = 5 if eased_caps else 4
    if _longest_streak(new_sec) > max_streak:
        return False
    if _longest_streak(new_fac) > max_streak:
        return False

    # Faculty teaching window: first-to-last slot span <= 7 slots (= 8 h band)
    if len(new_fac) >= 2 and not relaxed:
        window = new_fac[-1] - new_fac[0]
        max_window = 8 if eased_caps else 7
        if window > max_window:
            return False

    return True


def _has_adjacent_same_course(classes, course_id, section_id, slot):
    """
    Allow at most ONE consecutive repeat of the same theory/TUT course per section
    per day (i.e. 2 back-to-back slots OK; 3+ in a row is blocked).
    Labs (tuple slots) are excluded - their consecutive nature is intentional.
    Returns True (block placement) only when adding this slot would create
    2 or more already-adjacent same-course slots next to the new slot.
    """
    if slot is None:
        return False
    target_idx = slot.getIndex()
    target_day = get_day_prefix(slot.getId())

    # Collect indices of already-placed slots for this course+section on the same day
    same_course_day_indices = []
    for cls2 in classes:
        if cls2.getSlot() is None:
            continue
        if cls2.getCourse().getId() != course_id:
            continue
        if cls2.getSection().getId() != section_id:
            continue
        if isinstance(cls2.getSlot(), tuple):
            continue
        s2 = cls2.getSlot()
        if s2 is None:
            continue
        if get_day_prefix(s2.getId()) != target_day:
            continue
        same_course_day_indices.append(s2.getIndex())

    if not same_course_day_indices:
        return False

    # Check: would adding target_idx extend a run to 3+ consecutive slots?
    # Build the full sorted index list including the candidate slot.
    all_indices = sorted(same_course_day_indices + [target_idx])
    streak = 1
    for a, b in zip(all_indices, all_indices[1:]):
        if b - a == 1:
            streak += 1
            if streak >= 3:   # 3+ consecutive = block
                return True
        else:
            streak = 1
    return False


def sanitize_schedule_after_manual(schedule, data):
    """
    Manual (pre-assigned) classes are injected after the solver runs.
    To ensure "break <= 1 hour" and "no consecutive lectures" still hold,
    we remove any non-manual theory/TUT classes that would violate those
    constraints when evaluated against the rest of the schedule, then the
    repair pass can refill missing hours.
    """
    classes = schedule.getClasses()
    keep = []

    for cls in classes:
        if getattr(cls, "_manual_fixed", False):
            keep.append(cls)
            continue

        slot_obj = cls.getSlot()
        if slot_obj is None:
            keep.append(cls)
            continue

        # Labs are tuple-based; we keep the lab placement logic as-is.
        if isinstance(slot_obj, tuple):
            keep.append(cls)
            continue

        ctype = cls.getCourse().getCourseType()
        if ctype not in ("T", "TUT"):
            keep.append(cls)
            continue

        temp = [c for c in classes if c is not cls]
        sid = cls.getSection().getId()
        instructor_id = cls.getInstructor().getId()
        course_id = cls.getCourse().getId()

        ok = is_slot_assignable(
            temp,
            sid,
            instructor_id,
            slot_obj,
            max_section_daily=8,
            max_faculty_daily=5,
        )
        if ok and _has_adjacent_same_course(temp, course_id, sid, slot_obj):
            ok = False

        if ok:
            keep.append(cls)

    schedule.classes = keep
    schedule.numClashes = schedule.calculateClashes()
    schedule.fitness = schedule.calculateFitness()

def _collect_assigned_slot_ids(classes):
    out = set()
    for cls in classes:
        if cls.getSlot() is None:
            continue
        for s in cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),):
            out.add(s.getId())
    return out


def _required_slot_hours_for_data(data):
    total = 0
    for course in data.getCourses():
        h = max(0, int(course.getHoursPerWeek()))
        total += h
    return total


def _assigned_slot_hours_from_classes(classes):
    t = 0
    for cls in classes:
        if cls.getSlot() is None:
            continue
        slots = cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),)
        t += len(slots)
    return t


def _count_theory_placed_hours(classes, course_id, main_section_id):
    n = 0
    for cls in classes:
        if cls.getSlot() is None:
            continue
        c = cls.getCourse()
        if c.getId() != course_id or c.getSection().getId() != main_section_id:
            continue
        if c.getCourseType() in ("L", "TUT"):
            continue
        slots = cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),)
        n += len(slots)
    return n


def _consecutive_same_day_slot_pairs(data):
    slots = data.getSlots()
    pairs = []
    for i in range(len(slots) - 1):
        s1, s2 = slots[i], slots[i + 1]
        if s2.getIndex() != s1.getIndex() + 1:
            continue
        if s1.getId()[:-1] != s2.getId()[:-1]:
            continue
        pairs.append((s1, s2))
    return pairs


def _next_class_id(classes):
    return max((c.getId() for c in classes), default=-1) + 1


def _max_labs_per_day_for_section(data, sid):
    lab_course_count = sum(
        1
        for c in data.getCourses()
        if c.getSection().getId() == sid and c.getCourseType() == "L" and c.getHoursPerWeek() > 0
    )
    return 2 if lab_course_count > 5 else 1


def _get_batches_count(data, sid):
    """Return the number of lab batches for a section (read from Sections sheet BatchesCount)."""
    if hasattr(data, 'getBatchesCount'):
        return data.getBatchesCount(sid)
    return 2


def _try_place_theory_repair(classes, data, course, assigned_ids, class_id, relaxed=True, eased_caps=False, relaxed_same_day=False):
    sid = course.getSection().getId()

    # Build same-day subject map so we never place same subject twice on same day (unless relaxed).
    section_day_subjects_repair = defaultdict(set)
    for cls2 in classes:
        if cls2.getSlot() is None or cls2.getCourse().getCourseType() in ("L", "TUT"):
            continue
        if cls2.getSection().getId() != sid:
            continue
        s2 = cls2.getSlot() if not isinstance(cls2.getSlot(), tuple) else cls2.getSlot()[0]
        section_day_subjects_repair[get_day_prefix(s2.getId())].add(cls2.getCourse().getId())

    # Bias candidate slot order towards days with lower current section load.
    # This helps satisfy "6-8 hours/day" targets while still enforcing hard constraints in is_slot_assignable.
    slot_scan = list(sorted(data.getSlots(), key=lambda s: s.getIndex()))
    rnd.shuffle(slot_scan)  # tie-breaker randomness
    section_ids = {sid, f"{sid} (B1)", f"{sid} (B2)"}
    sec_day_total = defaultdict(int)
    for cls2 in classes:
        if cls2.getSlot() is None:
            continue
        if cls2.getSection().getId() not in section_ids:
            continue
        slots = cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else (cls2.getSlot(),)
        for s in slots:
            sec_day_total[get_day_prefix(s.getId())] += 1
    slot_scan.sort(key=lambda s: (sec_day_total.get(get_day_prefix(s.getId()), 0), rnd.random()))

    for s1 in slot_scan:
        s_day = s1.getId()[:-1]
        fixed_prefixes = Section.fixed_days.get(sid)
        if fixed_prefixes and get_day_prefix(s1.getId()) in fixed_prefixes:
            continue
        if s1.getId() in data.getBlockedSlots(sid):
            continue
        if data.isSlotBlocked(s1.getId(), sid, course.getCourseType()):
            continue
        # NOTE: assigned_ids is NOT checked here — different sections can legally
        # share the same time slot (different rooms / instructors). The actual
        # instructor and section busy checks below enforce real constraints.

        if _has_adjacent_same_course(classes, course.getId(), sid, s1):
            continue

        # Same subject must not appear on the same day (unless relaxed_same_day)
        if not relaxed_same_day and course.getId() in section_day_subjects_repair.get(get_day_prefix(s1.getId()), set()):
            continue

        possible_instructors = [
            i
            for i in course.getInstructors()
            if not data.isInstructorUnavailable(i.getId(), s1.getId())
        ]
        if not possible_instructors:
            continue

        instructor_busy = any(
            cls2.getSlot() is not None
            and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
            and cls2.getInstructor().getId() in [x.getId() for x in possible_instructors]
            for cls2 in classes
        )
        section_busy = any(
            cls2.getSlot() is not None
            and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
            and (
                cls2.getSection().getId() == sid
                or cls2.getSection().getId() == f"{sid} (B1)"
                or cls2.getSection().getId() == f"{sid} (B2)"
            )
            for cls2 in classes
        )
        if instructor_busy or section_busy:
            continue

        selected_instructor = None
        for inst in possible_instructors:
            if is_slot_assignable(
                classes, sid, inst.getId(), s1, relaxed=relaxed, eased_caps=eased_caps
            ):
                selected_instructor = inst
                break
        if selected_instructor is None:
            continue

        day_prefix = s1.getId()[:-1]
        # For single-batch sections (batches_count=1), fall back to lab rooms
        # for theory lectures when classrooms are full — smaller class size fits.
        _batches = _get_batches_count(data, sid)
        _room_pool = (
            data.getClassrooms() + data.getLabRooms()
            if course.getId() == "DEPT_ELEC"
            else data.getClassrooms()
        )
        def _free_rooms(pool):
            return [
                room for room in pool
                if day_prefix in room_day_prefix(room)
                and not any(
                    cls2.getSlot() is not None
                    and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                    and cls2.getClassroom().getId() == room.getId()
                    for cls2 in classes
                )
            ]
        valid_rooms = _free_rooms(_room_pool)
        # Single-batch overflow: if no classroom free, try lab rooms for theory
        if not valid_rooms and _batches < 2 and course.getId() != "DEPT_ELEC":
            valid_rooms = _free_rooms(data.getLabRooms())
        if not valid_rooms:
            continue

        cls = Class(class_id, course)
        cls.setSection(course.getSection())
        cls.setSlot(s1)
        cls.setInstructor(selected_instructor)
        cls.setClassroom(rnd.choice(valid_rooms))
        return cls
    return None


def _count_tut_placed_hours(classes, course_id, sid):
    n = 0
    for cls in classes:
        if cls.getSlot() is None:
            continue
        c = cls.getCourse()
        if c.getId() != course_id or c.getCourseType() != "TUT":
            continue
        if cls.getSection().getId() not in (f"{sid} (B1)", f"{sid} (B2)"):
            continue
        slots = cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),)
        n += len(slots)
    return n


def _try_place_tut_repair(
    classes, data, course, assigned_ids, class_id, batch_id, relaxed=False, eased_caps=False
):
    sid = course.getSection().getId()
    slot_scan = sorted(data.getSlots(), key=lambda s: s.getIndex())
    rnd.shuffle(slot_scan)  # randomise to explore different orderings each inner_try
    for s1 in slot_scan:
        fixed_prefixes = Section.fixed_days.get(sid)
        if fixed_prefixes and get_day_prefix(s1.getId()) in fixed_prefixes:
            continue
        if data.isSlotBlocked(s1.getId(), sid, course.getCourseType()):
            continue
        # Don't filter by assigned_ids — different sections can share the same slot.
        # The section_busy and instructor_busy checks below are the real constraints.

        if _has_adjacent_same_course(classes, course.getId(), batch_id, s1):
            continue

        if not relaxed:
            same_day_indices = [
                s.getIndex()
                for cls2 in classes
                for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                if cls2.getSection().getId() == batch_id and s.getId()[:-1] == s1.getId()[:-1]
            ]
            if same_day_indices and all(abs(s1.getIndex() - idx) > 1 for idx in same_day_indices):
                continue

        possible_instructors = [
            i for i in course.getInstructors()
            if not data.isInstructorUnavailable(i.getId(), s1.getId())
        ]
        if not possible_instructors:
            continue

        instructor_busy = any(
            cls2.getSlot() is not None
            and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
            and cls2.getInstructor().getId() in [x.getId() for x in possible_instructors]
            for cls2 in classes
        )
        section_busy = any(
            cls2.getSlot() is not None
            and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
            and cls2.getSection().getId() == batch_id
            for cls2 in classes
        )
        if instructor_busy or section_busy:
            continue

        selected_instructor = None
        for inst in possible_instructors:
            if is_slot_assignable(
                classes, sid, inst.getId(), s1, relaxed=relaxed, eased_caps=eased_caps
            ):
                selected_instructor = inst
                break
        if selected_instructor is None:
            continue

        day_prefix = s1.getId()[:-1]
        valid_rooms = [room for room in data.getClassrooms() if day_prefix in room_day_prefix(room)]
        if not valid_rooms:
            continue

        cls = Class(class_id, course)
        cls.setInstructor(selected_instructor)
        cls.setSection(Section(batch_id))
        cls.setClassroom(rnd.choice(valid_rooms))
        cls.setSlot(s1)
        return cls
    return None


def _try_place_lab_pair_repair(classes, data, sid, course_b1, course_b2, assigned_ids, class_id_start, batches_count=None):
    """Place a lab slot for a section.
    
    If batches_count < 2 (single-batch), only one B1 class is created (no B2).
    Only 1 lab room is required in that case.
    """
    if batches_count is None:
        batches_count = _get_batches_count(data, sid)
    single_batch = batches_count < 2

    labs = data.getLabRooms()
    min_labs_needed = 1 if single_batch else 2
    if len(labs) < min_labs_needed:
        return [], class_id_start

    b1_id = f"{sid} (B1)"
    b2_id = f"{sid} (B2)"
    max_labs_per_day = _max_labs_per_day_for_section(data, sid)
    pairs = _consecutive_same_day_slot_pairs(data)
    rnd.shuffle(pairs)
    section_day_labcount = defaultdict(lambda: defaultdict(int))
    for cls in classes:
        if cls.getSlot() is None or not isinstance(cls.getSlot(), tuple):
            continue
        batch = cls.getSection().getId()
        if batch not in (b1_id, b2_id):
            continue
        s0 = cls.getSlot()[0]
        lab_day = s0.getId()[:-1]
        section_day_labcount[batch][lab_day] += 1

    new_classes = []
    cid = class_id_start
    for start_slot, next_slot in pairs:
        if start_slot.getId() in assigned_ids or next_slot.getId() in assigned_ids:
            continue
        fixed_prefixes = Section.fixed_days.get(sid)
        if fixed_prefixes and get_day_prefix(start_slot.getId()) in fixed_prefixes:
            continue
        if data.isSlotBlocked(start_slot.getId(), sid, course_b1.getCourseType()) or data.isSlotBlocked(
            next_slot.getId(), sid, course_b1.getCourseType()
        ):
            continue
        lab_day = start_slot.getId()[:-1]
        if section_day_labcount[b1_id].get(lab_day, 0) >= max_labs_per_day:
            continue
        if not single_batch and section_day_labcount[b2_id].get(lab_day, 0) >= max_labs_per_day:
            continue

        instructors_b1 = [
            i
            for i in course_b1.getInstructors()
            if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
            and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
        ]
        if not instructors_b1:
            continue

        inst_b1 = instructors_b1[0] if len(instructors_b1) >= 2 else rnd.choice(instructors_b1)
        inst_b2 = None
        instructors_b2 = []

        if not single_batch:
            instructors_b2 = [
                i
                for i in course_b2.getInstructors()
                if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
                and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
            ]
            if not instructors_b2:
                continue
            inst_b2 = instructors_b2[1] if len(instructors_b2) >= 2 else rnd.choice(instructors_b2)

        # LAB placements also need break/gap + max load caps, otherwise the final
        # schedule can violate "break <= 1 hour" even if theory/TUT is clean.
        lab_day_prefix = get_day_prefix(start_slot.getId())
        MAX_SECTION_DAILY = 8
        MAX_FACULTY_DAILY = 7

        section_ids = {sid, f"{sid} (B1)", f"{sid} (B2)"}
        sec_day_indices = sorted(
            s.getIndex()
            for cls2 in classes
            for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
            if cls2.getSlot() is not None
            and cls2.getSection().getId() in section_ids
            and get_day_prefix(s.getId()) == lab_day_prefix
        )

        fac_b1_indices = sorted(
            s.getIndex()
            for cls2 in classes
            for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
            if cls2.getSlot() is not None
            and cls2.getInstructor().getId() == inst_b1.getId()
            and get_day_prefix(s.getId()) == lab_day_prefix
        )

        fac_b2_indices = []
        if inst_b2 is not None:
            fac_b2_indices = sorted(
                s.getIndex()
                for cls2 in classes
                for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                if cls2.getSlot() is not None
                and cls2.getInstructor().getId() == inst_b2.getId()
                and get_day_prefix(s.getId()) == lab_day_prefix
            )

        if len(sec_day_indices) + 2 > MAX_SECTION_DAILY:
            continue
        if len(fac_b1_indices) + 2 > MAX_FACULTY_DAILY:
            continue
        if inst_b2 is not None and len(fac_b2_indices) + 2 > MAX_FACULTY_DAILY:
            continue

        def violates_gap_and_streak(idxs):
            idxs = sorted(idxs)
            if any((b - a) > 2 for a, b in zip(idxs, idxs[1:])):
                return True
            longest = 1
            streak = 1
            for a, b in zip(idxs, idxs[1:]):
                if b - a == 1:
                    streak += 1
                    longest = max(longest, streak)
                else:
                    streak = 1
            return longest > 4

        if violates_gap_and_streak(sec_day_indices + [start_slot.getIndex(), next_slot.getIndex()]):
            continue
        if violates_gap_and_streak(fac_b1_indices + [start_slot.getIndex(), next_slot.getIndex()]):
            continue
        if violates_gap_and_streak(fac_b2_indices + [start_slot.getIndex(), next_slot.getIndex()]):
            continue

        cls1 = Class(cid, course_b1)
        cls1.setInstructor(inst_b1)
        cls1.setSection(Section(b1_id))
        cls1.setSlot((start_slot, next_slot))
        cls1.setClassroom(labs[0])
        new_classes.append(cls1)
        cid += 1

        if not single_batch and inst_b2 is not None:
            cls2 = Class(cid, course_b2)
            cls2.setInstructor(inst_b2)
            cls2.setSection(Section(b2_id))
            cls2.setSlot((start_slot, next_slot))
            cls2.setClassroom(labs[1] if len(labs) > 1 else labs[0])
            new_classes.append(cls2)
            cid += 1

        assigned_ids.add(start_slot.getId())
        assigned_ids.add(next_slot.getId())
        section_day_labcount[b1_id][lab_day] += 1
        if not single_batch:
            section_day_labcount[b2_id][lab_day] += 1
        return new_classes, cid
    return [], class_id_start


def _lab_rows_placed_for_course(classes, course_id, sid):
    n = 0
    for cls in classes:
        if cls.getCourse().getId() != course_id:
            continue
        if cls.getSection().getId() not in (f"{sid} (B1)", f"{sid} (B2)"):
            continue
        if cls.getSlot() and isinstance(cls.getSlot(), tuple) and len(cls.getSlot()) == 2:
            n += 1
    return n


def _count_tut_placed_for_batch(classes, course_id, batch_id):
    n = 0
    for cls in classes:
        if cls.getSlot() is None or cls.getCourse().getId() != course_id:
            continue
        if cls.getSection().getId() != batch_id:
            continue
        slots = cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),)
        n += len(slots)
    return n


def repair_individual_assignments(individual, data):
    """Fill missing theory/TUT/lab slot-hours using tiered relax rules (post-pass).
    Runs up to 8 inner loops per course to maximise fill rate.
    """
    classes = individual.classes
    assigned_ids = _collect_assigned_slot_ids(classes)

    # ---- Theory ----
    for course in data.getCourses():
        if course.getCourseType() in ("L", "TUT") or is_course_elective(course):
            continue
        sid = course.getSection().getId()
        need = max(0, int(course.getHoursPerWeek()))
        have = _count_theory_placed_hours(classes, course.getId(), sid)
        inner_tries = 0
        while have < need and inner_tries < 8:
            inner_tries += 1
            cid = _next_class_id(classes)
            ncls = None
            for relaxed, eased, relax_sd in (
                (False, False, False),
                (True, False, False),
                (True, True, False),
                (True, True, True),
            ):
                ncls = _try_place_theory_repair(
                    classes, data, course, assigned_ids, cid,
                    relaxed=relaxed, eased_caps=eased, relaxed_same_day=relax_sd
                )
                if ncls is not None:
                    break
            if ncls is None:
                break
            classes.append(ncls)
            assigned_ids.add(ncls.getSlot().getId())
            have += 1

    # ---- TUT ----
    for course in data.getCourses():
        if course.getCourseType() != "TUT" or is_course_elective(course):
            continue
        sid = course.getSection().getId()
        b1, b2 = f"{sid} (B1)", f"{sid} (B2)"
        need = max(0, int(course.getHoursPerWeek()))
        have = _count_tut_placed_hours(classes, course.getId(), sid)
        inner_tries = 0
        while have < need and inner_tries < 8:
            inner_tries += 1
            bc1 = _count_tut_placed_for_batch(classes, course.getId(), b1)
            bc2 = _count_tut_placed_for_batch(classes, course.getId(), b2)
            batch_id = b1 if bc1 <= bc2 else b2
            cid = _next_class_id(classes)
            ncls = None
            for relaxed, eased in ((False, False), (True, False), (True, True), (True, True)):
                ncls = _try_place_tut_repair(
                    classes, data, course, assigned_ids, cid, batch_id,
                    relaxed=relaxed, eased_caps=eased
                )
                if ncls is not None:
                    break
            if ncls is None:
                break
            classes.append(ncls)
            assigned_ids.add(ncls.getSlot().getId())
            have += 1

    # ---- Labs ----
    section_ids = {c.getSection().getId() for c in data.getCourses()}
    for sid in section_ids:
        lab_courses = [
            c
            for c in data.getCourses()
            if c.getSection().getId() == sid and c.getCourseType() == "L" and c.getHoursPerWeek() > 0 and not is_course_elective(c)
        ]
        if not lab_courses:
            continue
        batches_count = _get_batches_count(data, sid)
        for i, lc in enumerate(lab_courses):
            needed_rows = 1 if batches_count < 2 else 2
            inner_tries = 0
            while _lab_rows_placed_for_course(classes, lc.getId(), sid) < needed_rows and inner_tries < 3:
                inner_tries += 1
                partner = lab_courses[(i + 1) % len(lab_courses)]
                cid0 = _next_class_id(classes)
                placed, _ = _try_place_lab_pair_repair(
                    classes, data, sid, lc, partner, assigned_ids, cid0,
                    batches_count=batches_count
                )
                if placed:
                    classes.extend(placed)
                    for p in placed:
                        for s in p.getSlot():
                            assigned_ids.add(s.getId())
                else:
                    break

    # ---- Elective Theory repair ----
    # Elective theory courses have 6 hours each and are high-value.
    # If some were missed in init, try to fill them now with relaxed constraints.
    elec_theory = [
        c for c in data.getCourses()
        if c.getCourseType() not in ("L", "TUT") and is_course_elective(c)
    ]
    for course in elec_theory:
        sid = course.getSection().getId()
        need = max(0, int(course.getHoursPerWeek()))
        have = _count_theory_placed_hours(classes, course.getId(), sid)
        inner_tries = 0
        while have < need and inner_tries < 8:
            inner_tries += 1
            cid = _next_class_id(classes)
            ncls = None
            for relaxed, eased, relax_sd in (
                (True, False, False),
                (True, True, False),
                (True, True, True),
            ):
                ncls = _try_place_theory_repair(
                    classes, data, course, assigned_ids, cid,
                    relaxed=relaxed, eased_caps=eased, relaxed_same_day=relax_sd
                )
                if ncls is not None:
                    break
            if ncls is None:
                break
            classes.append(ncls)
            assigned_ids.add(ncls.getSlot().getId())
            have += 1

    individual.classes = classes
    individual.numClashes = individual.calculateClashes()
    individual.fitness = individual.calculateFitness()
    # Group elective lab courses by (year_prefix, base_subject_name) — each group
    # should have exactly one 2-slot window shared across sections of the same year.
    # If not yet placed for a section, try to place it at a slot where ALL instructors
    # are free and not double-booked with already-committed elective lab slots.
    elec_lab_groups = defaultdict(list)   # (year, base_subj) -> [course, ...]
    for course in data.getCourses():
        if course.getCourseType() == 'L' and course.getHoursPerWeek() > 0 and is_course_elective(course):
            key = get_elective_lab_group_key(course)
            elec_lab_groups[key].append(course)

    # Build a map of slots already used for elective labs (to detect cross-section commits)
    elec_lab_committed_repair = defaultdict(set)  # instructor_id -> set of slot_ids
    for cls in classes:
        if cls.getSlot() is None or not isinstance(cls.getSlot(), tuple):
            continue
        if not is_course_elective(cls.getCourse()) or cls.getCourse().getCourseType() != 'L':
            continue
        for s in cls.getSlot():
            elec_lab_committed_repair[cls.getInstructor().getId()].add(s.getId())

    for (year_prefix, base_subj), grp_courses in elec_lab_groups.items():
        # Group by section: each section needs its own elective lab slot
        by_section = defaultdict(list)
        for c in grp_courses:
            by_section[c.getSection().getId()].append(c)

        for sid, sec_courses in by_section.items():
            b1_id = f"{sid} (B1)"
            # Check if already placed for this section
            already = sum(
                1 for cls in classes
                if cls.getCourse().getId() in [c.getId() for c in sec_courses]
                and isinstance(cls.getSlot(), tuple)
            )
            if already >= len(sec_courses):
                continue

            labs_avail = data.getLabRooms()
            if len(labs_avail) < len(sec_courses):
                continue

            pairs = _consecutive_same_day_slot_pairs(data)
            rnd.shuffle(pairs)
            for start_slot, next_slot in pairs:
                if (data.isSlotBlocked(start_slot.getId(), sid, 'L')
                        or data.isSlotBlocked(next_slot.getId(), sid, 'L')):
                    continue
                fixed_prefixes = Section.fixed_days.get(sid)
                if fixed_prefixes and get_day_prefix(start_slot.getId()) in fixed_prefixes:
                    continue

                # Check section not already busy at this slot
                section_ids_check = {sid, b1_id, f"{sid} (B2)"}
                sec_busy = any(
                    cls2.getSlot() is not None and cls2.getSection().getId() in section_ids_check
                    and any(s.getId() in (start_slot.getId(), next_slot.getId())
                            for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                    for cls2 in classes
                )
                if sec_busy:
                    continue

                # Collect globally busy instructors at this slot
                globally_busy_insts = {
                    cls2.getInstructor().getId()
                    for cls2 in classes
                    if cls2.getSlot() is not None and cls2.getInstructor() is not None
                    and any(s.getId() in (start_slot.getId(), next_slot.getId())
                            for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                }
                # Add cross-section elective lab commitments
                for inst_id, committed_slots in elec_lab_committed_repair.items():
                    if start_slot.getId() in committed_slots or next_slot.getId() in committed_slots:
                        globally_busy_insts.add(inst_id)

                used_labs = {
                    cls2.getClassroom().getId()
                    for cls2 in classes
                    if cls2.getSlot() is not None and isinstance(cls2.getSlot(), tuple)
                    and cls2.getClassroom() is not None
                    and any(s.getId() in (start_slot.getId(), next_slot.getId()) for s in cls2.getSlot())
                }
                avail_labs = [l for l in labs_avail if l.getId() not in used_labs]
                if len(avail_labs) < len(sec_courses):
                    continue

                # Try to find conflict-free instructor for each parallel elective lab
                selected = []
                locally_reserved = set()
                all_good = True
                for course in sec_courses:
                    possible = [
                        i for i in course.getInstructors()
                        if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
                        and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
                        and i.getId() not in globally_busy_insts
                        and i.getId() not in locally_reserved
                    ]
                    if not possible:
                        all_good = False; break
                    chosen = possible[0]
                    selected.append((course, chosen))
                    locally_reserved.add(chosen.getId())

                if not all_good or len(selected) != len(sec_courses):
                    continue

                cid = _next_class_id(classes)
                for (course, inst), lab in zip(selected, avail_labs):
                    cls_new = Class(cid, course)
                    cls_new.setSection(Section(b1_id))
                    cls_new.setSlot((start_slot, next_slot))
                    cls_new.setInstructor(inst)
                    cls_new.setClassroom(lab)
                    classes.append(cls_new)
                    cid += 1
                    elec_lab_committed_repair[inst.getId()].add(start_slot.getId())
                    elec_lab_committed_repair[inst.getId()].add(next_slot.getId())
                    assigned_ids.add(start_slot.getId())
                    assigned_ids.add(next_slot.getId())
                break


def schedule_selection_key(individual, data):
    """Prefer higher true accuracy, then lower missing, then fewer conflicts."""
    a = compute_schedule_analytics(individual, data)
    acc = float(a.get("accuracy_percent", 0) or 0)
    missing = int(a.get("assignment", {}).get("missing_slot_hours", 0) or 0)
    return (acc, -missing, -individual.getConflicts(), individual.getFitness())

class Classroom:
    def __init__(self, room_id, available_days=None):
        self._id = room_id
        self._available_days = available_days or ['Mon', 'Tue', 'Wed', 'Thurs', 'Fri']
    def getId(self): return self._id
    def getAvailableDays(self): return self._available_days

class Slots:
    def __init__(self, slot_id, time, index):
        self._id = slot_id; self._time = time; self._index = index
    def getId(self): return self._id
    def getTime(self): return self._time
    def getIndex(self): return self._index

class Instructor:
    def __init__(self, id, name):
        self._id = id; self._name = name
    def getId(self): return self._id
    def getName(self): return self._name

class Section:
    fixed_days = {}
    def __init__(self, id): self._id = id
    def getId(self): return self._id

class Course:
    def __init__(self, id, name, instructors, section, hoursPerWeek, course_type):
        self._id = id; self._name = name; self._instructors = instructors
        self._section = section; self._hoursPerWeek = hoursPerWeek; self._course_type = course_type
    def getId(self): return self._id
    def getName(self): return self._name
    def getInstructors(self): return self._instructors
    def getSection(self): return self._section
    def getHoursPerWeek(self): return self._hoursPerWeek
    def getCourseType(self): return self._course_type

class Class:
    def __init__(self, id, course):
        self._id = id; self._course = course
        self._section = None; self._instructor = None; self._slot = None; self._room = None
    def getId(self): return self._id
    def getCourse(self): return self._course
    def getSection(self): return self._section
    def getInstructor(self): return self._instructor
    def getSlot(self): return self._slot
    def getClassroom(self): return self._room
    def setInstructor(self, instructor): self._instructor = instructor
    def setSection(self, section): self._section = section
    def setSlot(self, slot): self._slot = slot
    def setClassroom(self, room): self._room = room

class ModifiedInput:
    def __init__(
        self,
        excel_path,
        classrooms_data,
        lab_rooms_data,
        fixed_slots_data,
        manual_allocations_data=None,
        visiting_constraints_data=None
    ):
        self._classrooms = []; self._labrooms = []; self._slots = []
        self._instructors = []; self._sections = []; self._courses = []
        self._section_fixed_theory = {}; self._section_fixed_lab = {}
        self._instructor_blocked_slots = defaultdict(set)
        self._instructor_excluded_days = defaultdict(set)
        self._required_slot_hours_raw = 0
        self._required_by_type_raw = defaultdict(int)
        self._required_by_course_raw = defaultdict(int)
        # Global room-type blocking: theory-fixed slots keep lab rooms vacant;
        # lab-fixed slots keep classrooms vacant at those times.
        self._global_theory_fixed_slots = set()  # labs blocked here
        self._global_lab_fixed_slots = set()     # classrooms blocked here
        self._global_all_fixed_slots = set()     # ALL rooms blocked here (fixed slot hours)
        # BatchesCount per section (read from Sections sheet, default 2)
        self._section_batches_count = {}
        
        # Load Excel data
        df_instructors = pd.read_excel(excel_path, sheet_name='Instructors')
        df_sections = pd.read_excel(excel_path, sheet_name='Sections')
        df_courses = pd.read_excel(excel_path, sheet_name='Courses')
        
        # Create slots
        for sid, time, idx in FIXED_SLOTS: 
            self._slots.append(Slots(sid, time, idx))
            
        # Create instructors
        for _, row in df_instructors.iterrows():
            if pd.isna(row['ID']): continue
            inst_id = f"I{int(row['ID'])}" if isinstance(row['ID'], (int, float)) else str(row['ID']).strip()
            self._instructors.append(Instructor(inst_id, str(row['Name'])))
            
        # Create sections
        for _, row in df_sections.iterrows():
            if pd.isna(row.get('SectionID', None)): continue
            section_id = str(row['SectionID']).strip(); 
            section = Section(section_id)
            # Read BatchesCount dynamically (default 2 if missing/NaN)
            batches_raw = row.get('BatchesCount', 2)
            try:
                batches_count = int(batches_raw) if not pd.isna(batches_raw) else 2
            except (ValueError, TypeError):
                batches_count = 2
            self._section_batches_count[section_id] = max(1, batches_count)
            raw_fixed_day = row.get('FixedDay')
            fixed_prefixes = set()
            if not pd.isna(raw_fixed_day):
                s = str(raw_fixed_day).strip()
                if s and s.lower() != "nan":
                    parts = re.split(r"[,;/]", s)
                    for part in parts:
                        p = day_token_to_prefix(part)
                        if p:
                            fixed_prefixes.add(p)
                            continue
                        token = str(part).strip()
                        if not token:
                            continue
                        tu = token.upper()
                        if tu in {"M", "T", "W", "F"}:
                            fixed_prefixes.add(tu)
                        elif tu.startswith("TH"):
                            fixed_prefixes.add("Th")
            if fixed_prefixes:
                Section.fixed_days[section_id] = fixed_prefixes
            self._sections.append(section)
            
        # Manual hour subtraction to avoid redundancy
        course_hour_reduction = defaultdict(int)
        for item in (manual_allocations_data or []):
            course_id = str(item.get('course_id', '')).strip()
            section_id = str(item.get('section_id', '')).strip()
            hours = int(item.get('hours', 1) or 1)
            if course_id and section_id and hours > 0:
                course_hour_reduction[(course_id, section_id)] += hours

            instructor_id = str(item.get('instructor_id', '')).strip()
            day = str(item.get('day', '')).strip().lower()
            time_range = str(item.get('time_range', '')).strip()
            if instructor_id and day and time_range:
                slot_input = f"{day} ({time_range})"
                self._instructor_blocked_slots[instructor_id].update(parse_fixed_slot_input(slot_input))

        for item in (visiting_constraints_data or []):
            instructor_id = str(item.get('instructor_id', '')).strip()
            excluded_days = item.get('excluded_days', [])
            if not instructor_id:
                continue
            for d in excluded_days:
                prefix = DAY_PREFIX_MAP.get(str(d).strip().lower())
                if not prefix:
                    prefix = day_token_to_prefix(str(d).strip())
                if prefix:
                    self._instructor_excluded_days[instructor_id].add(prefix)

        for inst_id, prefixes in parse_instructor_fixed_days_from_sheet1(excel_path).items():
            self._instructor_excluded_days[inst_id].update(prefixes)

        # Create courses
        section_map = {s.getId(): s for s in self._sections}
        instructor_map = {i.getId(): i for i in self._instructors}
        
        for _, row in df_courses.iterrows():
            course_id = str(row['ID']); course_name = str(row['Name'])
            hours_per_week = int(row['Hours']); course_type_raw = str(row['T/L']).strip().upper()
            if course_type_raw == 'TUT': course_type = 'TUT'
            elif course_type_raw == 'T': course_type = 'T'
            elif course_type_raw == 'L': course_type = 'L'
            elif course_type_raw == 'E': course_type = 'E' 
            else: course_type = 'T'
            section_id = str(row['SectionID']); raw_instructor = row['Instructor ID']
            instructors = []
            if not pd.isna(raw_instructor):
                parts = str(raw_instructor).split(',')
                for part in parts:
                    part = part.strip()
                    if ':' in part:
                        inst_id, count = part.split(':')
                        inst_id = inst_id.strip(); count = int(count.strip())
                        if inst_id in instructor_map:
                            instructors.extend([instructor_map[inst_id]] * count)
                    else:
                        inst_id = part.strip()
                        if inst_id in instructor_map: instructors.append(instructor_map[inst_id])
            if section_id in section_map:
                # Raw required hours from input sheet (all sections), before any manual reductions.
                raw_hours = max(0, int(hours_per_week))
                self._required_slot_hours_raw += raw_hours
                self._required_by_type_raw[course_type] += raw_hours
                self._required_by_course_raw[(course_id, section_id, course_type)] += raw_hours
                adjusted_hours = max(0, hours_per_week - course_hour_reduction[(course_id, section_id)])
                self._courses.append(Course(course_id, course_name, instructors, section_map[section_id], adjusted_hours, course_type))
        
        # Create classrooms from frontend data
        for classroom_data in classrooms_data:
            room_id = classroom_data['id']
            available_days = classroom_data['available_days']
            self._classrooms.append(Classroom(room_id, available_days))
            
        # Create lab rooms from frontend data
        for lab_data in lab_rooms_data:
            lab_id = lab_data['id']
            available_days = lab_data.get('available_days', ['Mon', 'Tue', 'Wed', 'Thurs', 'Fri'])
            self._labrooms.append(Classroom(lab_id, available_days))
            
        # Process fixed slots from frontend data
        for section_id_key, slots_data in fixed_slots_data.items():
            section_id_list = [s.strip() for s in str(section_id_key).split(',')]
            theory_slots = set()
            lab_slots = set()
            for slot_data in slots_data:
                slot_type = slot_data.get('type', 'theory')
                day = slot_data.get('day', '').lower()
                time_range = slot_data.get('time_range', '')
                
                if day and time_range:
                    slot_input = f"{day} ({time_range})"
                    parsed_slots = parse_fixed_slot_input(slot_input)
                    if slot_type == 'theory':
                        theory_slots.update(parsed_slots)
                    else:
                        lab_slots.update(parsed_slots)
            
            # Accumulate global room-type blocking
            if theory_slots:
                self._global_theory_fixed_slots.update(theory_slots)  # labs kept vacant here
                self._global_all_fixed_slots.update(theory_slots)     # all rooms blocked during fixed hours
            if lab_slots:
                self._global_lab_fixed_slots.update(lab_slots)        # classrooms kept vacant here
                self._global_all_fixed_slots.update(lab_slots)        # all rooms blocked during fixed hours
            for section_id in section_id_list:
                if section_id:
                    if theory_slots:
                        self._section_fixed_theory.setdefault(section_id, set()).update(theory_slots)
                    if lab_slots:
                        self._section_fixed_lab.setdefault(section_id, set()).update(lab_slots)

        # Pre-assigned lectures: block these slots for the section so the generator
        # does not place another class for the same section at the same time.
        # Block both theory and lab slot types so the pre-assigned slot stays clear.
        for item in (manual_allocations_data or []):
            section_id = str(item.get('section_id', '')).strip()
            day = str(item.get('day', '')).strip().lower()
            time_range = str(item.get('time_range', '')).strip()
            pre_type = str(item.get('type', 'T')).strip().upper()
            if section_id and day and time_range:
                parsed = parse_fixed_slot_input(f"{day} ({time_range})")
                if parsed:
                    # Block for theory/TUT placements always
                    self._section_fixed_theory.setdefault(section_id, set()).update(parsed)
                    # If the pre-assigned slot is a lab, also block lab slot usage
                    if pre_type == 'L':
                        self._section_fixed_lab.setdefault(section_id, set()).update(parsed)

    def getClassrooms(self): return self._classrooms
    def getLabRooms(self): return self._labrooms
    def getSlots(self): return self._slots
    def getInstructors(self): return self._instructors
    def getSections(self): return self._sections
    def getCourses(self): return self._courses
    def getRequiredSlotHoursRaw(self): return self._required_slot_hours_raw
    def getRequiredByTypeRaw(self): return dict(self._required_by_type_raw)
    def getRequiredByCourseRaw(self): return dict(self._required_by_course_raw)
    def getBatchesCount(self, section_id): return self._section_batches_count.get(section_id, 2)
    def getGlobalTheoryFixedSlots(self): return self._global_theory_fixed_slots
    def getGlobalLabFixedSlots(self): return self._global_lab_fixed_slots
    def getGlobalAllFixedSlots(self): return self._global_all_fixed_slots
    
    def isSlotBlocked(self, slot_id, section_id=None, course_type=None):
        if section_id:
            if course_type in ("T", "TUT"):
                if slot_id in self._section_fixed_theory.get(section_id, set()):
                    return True
            if course_type == "L":
                if slot_id in self._section_fixed_lab.get(section_id, set()):
                    return True
        else:
            for sid, slots in self._section_fixed_theory.items():
                if course_type in ("T", "TUT") and slot_id in slots:
                    return True
            for sid, slots in self._section_fixed_lab.items():
                if course_type == "L" and slot_id in slots:
                    return True
        # Global room-type blocking: theory-fixed slots block labs; lab-fixed slots block classrooms
        if course_type == "L" and slot_id in self._global_theory_fixed_slots:
            return True  # lab rooms kept vacant at theory-fixed slots
        if course_type in ("T", "TUT") and slot_id in self._global_lab_fixed_slots:
            return True  # classrooms kept vacant at lab-fixed slots
        # Block ALL scheduling during globally fixed slot hours
        if slot_id in self._global_all_fixed_slots:
            return True
        return False

    def getBlockedSlots(self, section_id=None):
        if section_id:
            return set(self._section_fixed_theory.get(section_id, set())) | \
                   set(self._section_fixed_lab.get(section_id, set()))
        else:
            blocked = set()
            for slots in self._section_fixed_theory.values():
                blocked.update(slots)
            for slots in self._section_fixed_lab.values():
                blocked.update(slots)
            return blocked

    def isInstructorUnavailable(self, instructor_id, slot_id):
        day_prefix = get_day_prefix(slot_id)
        if slot_id in self._instructor_blocked_slots.get(instructor_id, set()):
            return True
        if day_prefix in self._instructor_excluded_days.get(instructor_id, set()):
            return True
        return False

class Individual:
    def __init__(self):
        self.classes = []
        
    def initialize(self, data):
        classes = []
        class_id = 0
        section_lab_courses = {}
        section_last_slot_index = {}
        assigned_slots = set()
        section_day_labcount = {}
        section_day_counts = {}

        # elective_lab_courses: key = section_id → list of elective lab courses for that section.
        # Within a section, all elective labs run IN PARALLEL at the SAME slot (students pick one).
        # Across sections of the same year, each section gets a DIFFERENT slot to avoid faculty
        # conflicts (same instructor teaches ADSA Lab to 3_1 at slot X, then 3_2 at slot Y).
        # We track elec_lab_instructor_slots: instructor_id → set of slot_ids already committed to
        # elective labs, so we never double-book I3 or I4 across sections.
        elective_lab_courses = {}   # section_id → [course, ...]
        for course in data.getCourses():
            sid = course.getSection().getId()
            section_blocked = data.getBlockedSlots(sid)
            assigned_slots.update(section_blocked)
            if course.getCourseType() == 'L' and course.getHoursPerWeek() > 0:
                if is_course_elective(course):
                    elective_lab_courses.setdefault(sid, []).append(course)
                else:
                    section_lab_courses.setdefault(sid, []).append(course)

        # LAB ELECTIVES processing
        # Strategy:
        #   • Group by SECTION — each section's elective labs run in parallel at the same 2-slot window.
        #     (e.g. 3_1: ADSA Lab ∥ HMI Lab at slot X; 3_2: ADSA Lab ∥ HMI Lab at slot Y)
        #   • Within a section, all elective lab instructors must be free at the chosen slot AND
        #     not already committed to another section's elective lab at that same slot.
        #   • We maintain elec_lab_committed: instructor_id → set of slot_ids used for elective labs
        #     across ALL sections processed so far, preventing I3/I4 from being double-booked.
        elec_lab_committed = defaultdict(set)   # instructor_id → set of slot_ids used for elec labs

        for sid, elec_labs in elective_lab_courses.items():
            if not elec_labs: continue
            max_hours = max(c.getHoursPerWeek() for c in elec_labs)
            hours_placed = 0
            pair_list = _consecutive_same_day_slot_pairs(data)
            rnd.shuffle(pair_list)

            for start_slot, next_slot in pair_list:
                if hours_placed >= max_hours: break

                # Section-level slot availability
                all_good = True
                if (data.isSlotBlocked(start_slot.getId(), sid, 'L')
                        or data.isSlotBlocked(next_slot.getId(), sid, 'L')):
                    continue

                labs_avail = data.getLabRooms()
                if len(labs_avail) < len(elec_labs):
                    continue

                used_labs = {
                    cls2.getClassroom().getId()
                    for cls2 in classes
                    if cls2.getSlot() is not None and isinstance(cls2.getSlot(), tuple)
                    and cls2.getClassroom() is not None
                    and (cls2.getSlot()[0].getId() == start_slot.getId()
                         or cls2.getSlot()[1].getId() == next_slot.getId())
                }
                avail_labs = [l for l in labs_avail if l.getId() not in used_labs]
                if len(avail_labs) < len(elec_labs):
                    continue

                # Build set of instructors busy at this slot:
                # (a) already-placed classes globally, (b) elective labs committed in other sections
                globally_busy_insts = {
                    cls2.getInstructor().getId()
                    for cls2 in classes
                    if cls2.getSlot() is not None and cls2.getInstructor() is not None
                    and any(s.getId() in (start_slot.getId(), next_slot.getId())
                            for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                }
                # Add cross-section elective lab commitments
                for inst_id, committed_slots in elec_lab_committed.items():
                    if start_slot.getId() in committed_slots or next_slot.getId() in committed_slots:
                        globally_busy_insts.add(inst_id)

                # Try to assign a unique, conflict-free instructor to each parallel elective lab
                selected_instructors = []
                locally_reserved = set()   # instructor ids chosen for THIS section at THIS slot
                for course in elec_labs:
                    possible_instructors = [
                        i for i in course.getInstructors()
                        if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
                        and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
                    ]
                    best_inst = None
                    for inst in possible_instructors:
                        if inst.getId() in globally_busy_insts:
                            continue
                        if inst.getId() in locally_reserved:
                            continue
                        best_inst = inst
                        break

                    if not best_inst:
                        all_good = False; break
                    selected_instructors.append(best_inst)
                    locally_reserved.add(best_inst.getId())

                # Belt-and-suspenders: if the loop completed normally but didn't
                # collect enough instructors (shouldn't happen, but guards any edge case)
                if all_good and len(selected_instructors) < len(elec_labs):
                    all_good = False

                # Safety guard: re-verify both lists are long enough before placement.
                # avail_labs or selected_instructors could be shorter than elec_labs
                # if a concurrent modification or logic edge-case shortened them.
                if all_good and (
                    len(selected_instructors) >= len(elec_labs)
                    and len(avail_labs) >= len(elec_labs)
                ):
                    for inst, course, lab in zip(selected_instructors, elec_labs, avail_labs):
                        cls = Class(class_id, course)
                        cls.setSection(course.getSection())
                        cls.setSlot((start_slot, next_slot))
                        cls.setInstructor(inst)
                        cls.setClassroom(lab)
                        classes.append(cls)
                        class_id += 1
                        # Commit this instructor to these slots globally for elective labs
                        elec_lab_committed[inst.getId()].add(start_slot.getId())
                        elec_lab_committed[inst.getId()].add(next_slot.getId())
                    assigned_slots.add(start_slot.getId())
                    assigned_slots.add(next_slot.getId())
                    hours_placed += 2

        # Lab courses processing
        for sid, lab_courses in section_lab_courses.items():
            b1_id = f"{sid} (B1)"
            b2_id = f"{sid} (B2)"
            batches_count = _get_batches_count(data, sid)
            max_labs_per_day = _max_labs_per_day_for_section(data, sid)
            # If only 1 batch (e.g. NEP half-class intern), skip B2 lab scheduling
            if batches_count < 2:
                lab_courses = lab_courses  # only B1 labs scheduled below
                b2_id = None  # signals single-batch mode
            section_last_slot_index[b1_id] = 0
            if b2_id is not None:
                section_last_slot_index[b2_id] = 0
            shuffled_courses = lab_courses.copy()
            rnd.shuffle(shuffled_courses)

            for i in range(len(shuffled_courses)):
                course_b1 = shuffled_courses[i]
                course_b2 = shuffled_courses[(i + 1) % len(shuffled_courses)] if len(shuffled_courses) > 1 else shuffled_courses[i]
                placed = False
                labs = data.getLabRooms()
                if len(labs) < 2:
                    continue

                def try_lab_at(start_slot, next_slot, relax_lab_limit=False):
                    nonlocal placed, class_id
                    fixed_prefixes = Section.fixed_days.get(sid)
                    if fixed_prefixes and get_day_prefix(start_slot.getId()) in fixed_prefixes:
                        return False
                    if (data.isSlotBlocked(start_slot.getId(), sid, course_b1.getCourseType())
                            or data.isSlotBlocked(next_slot.getId(), sid, course_b1.getCourseType())):
                        return False
                    lab_day = start_slot.getId()[:-1]
                    b2_limit_ok = (b2_id is None or
                        section_day_labcount.get(b2_id, {}).get(lab_day, 0) < max_labs_per_day)
                    if (
                        section_day_labcount.get(b1_id, {}).get(lab_day, 0) >= max_labs_per_day
                        or not b2_limit_ok
                    ):
                        return False
                    if start_slot.getId() in assigned_slots or next_slot.getId() in assigned_slots:
                        return False
                    instructors_b1 = [
                        i for i in course_b1.getInstructors()
                        if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
                        and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
                    ]
                    if not instructors_b1:
                        return False
                    inst_b1 = instructors_b1[0] if len(instructors_b1) >= 2 else rnd.choice(instructors_b1)
                    # Single-batch mode: skip B2 entirely
                    if b2_id is None:
                        inst_b2 = None
                        instructors_b2 = []
                    else:
                        instructors_b2 = [
                            i for i in course_b2.getInstructors()
                            if not data.isInstructorUnavailable(i.getId(), start_slot.getId())
                            and not data.isInstructorUnavailable(i.getId(), next_slot.getId())
                        ]
                        if not instructors_b2:
                            return False
                        inst_b2 = instructors_b2[1] if len(instructors_b2) >= 2 else rnd.choice(instructors_b2)

                    # Enforce break<=1h + max continuous teaching for LAB placements too.

                    lab_day_prefix = get_day_prefix(start_slot.getId())
                    MAX_SECTION_DAILY = 8
                    MAX_FACULTY_DAILY = 7

                    section_ids = {sid, f"{sid} (B1)", f"{sid} (B2)"}
                    sec_day_indices = sorted(
                        s.getIndex()
                        for cls2 in classes
                        for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                        if cls2.getSlot() is not None
                        and cls2.getSection().getId() in section_ids
                        and get_day_prefix(s.getId()) == lab_day_prefix
                    )

                    fac_b1_indices = sorted(
                        s.getIndex()
                        for cls2 in classes
                        for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                        if cls2.getSlot() is not None
                        and cls2.getInstructor().getId() == inst_b1.getId()
                        and get_day_prefix(s.getId()) == lab_day_prefix
                    )

                    # Single-batch: skip B2 faculty load checks entirely
                    fac_b2_indices = []
                    if b2_id is not None and inst_b2 is not None:
                        fac_b2_indices = sorted(
                            s.getIndex()
                            for cls2 in classes
                            for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                            if cls2.getSlot() is not None
                            and cls2.getInstructor().getId() == inst_b2.getId()
                            and get_day_prefix(s.getId()) == lab_day_prefix
                        )

                    if len(sec_day_indices) + 2 > MAX_SECTION_DAILY:
                        return False
                    if len(fac_b1_indices) + 2 > MAX_FACULTY_DAILY:
                        return False
                    if b2_id is not None and len(fac_b2_indices) + 2 > MAX_FACULTY_DAILY:
                        return False

                    def violates_gap_and_streak(idxs):
                        idxs = sorted(idxs)
                        if any((b - a) > 2 for a, b in zip(idxs, idxs[1:])):
                            return True
                        longest = 1
                        streak = 1
                        for a, b in zip(idxs, idxs[1:]):
                            if b - a == 1:
                                streak += 1
                                longest = max(longest, streak)
                            else:
                                streak = 1
                        return longest > 4

                    if violates_gap_and_streak(sec_day_indices + [start_slot.getIndex(), next_slot.getIndex()]):
                        return False
                    if violates_gap_and_streak(fac_b1_indices + [start_slot.getIndex(), next_slot.getIndex()]):
                        return False
                    if violates_gap_and_streak(fac_b2_indices + [start_slot.getIndex(), next_slot.getIndex()]):
                        return False

                    if not relax_lab_limit:
                        # Schedule no more than the section's max lab allowed daily limit
                        if section_day_labcount.get(b1_id, {}).get(lab_day, 0) >= max_labs_per_day:
                            return False
                        if section_day_labcount.get(b2_id, {}).get(lab_day, 0) >= max_labs_per_day:
                            return False

                    assigned_slots.add(start_slot.getId())
                    assigned_slots.add(next_slot.getId())
                    section_day_labcount.setdefault(b1_id, {}).setdefault(lab_day, 0)
                    section_day_labcount[b1_id][lab_day] += 1
                    cls1 = Class(class_id, course_b1)
                    cls1.setInstructor(inst_b1)
                    cls1.setSection(Section(b1_id))
                    cls1.setSlot((start_slot, next_slot))
                    cls1.setClassroom(labs[0])
                    classes.append(cls1)
                    class_id += 1
                    if b2_id is not None and inst_b2 is not None:
                        section_day_labcount.setdefault(b2_id, {}).setdefault(lab_day, 0)
                        section_day_labcount[b2_id][lab_day] += 1
                        cls2 = Class(class_id, course_b2)
                        cls2.setInstructor(inst_b2)
                        cls2.setSection(Section(b2_id))
                        cls2.setSlot((start_slot, next_slot))
                        cls2.setClassroom(labs[1] if len(labs) > 1 else labs[0])
                        classes.append(cls2)
                        class_id += 1
                    return True

                pair_list = _consecutive_same_day_slot_pairs(data)
                rnd.shuffle(pair_list)
                for start_slot, next_slot in pair_list:
                    if try_lab_at(start_slot, next_slot, relax_lab_limit=False):
                        placed = True
                        break
                if not placed:
                    for attempt in range(LAB_RANDOM_ATTEMPTS):
                        start_slot = rnd.choice(data.getSlots())
                        next_idx = start_slot.getIndex() + 1
                        if next_idx >= len(data.getSlots()):
                            continue
                        next_slot = data.getSlots()[next_idx]
                        if start_slot.getId()[:-1] != next_slot.getId()[:-1]:
                            continue
                        relax_now = attempt > (LAB_RANDOM_ATTEMPTS // 2)
                        if try_lab_at(start_slot, next_slot, relax_lab_limit=relax_now):
                            placed = True
                            break

        # TUTORIALS processing
        for course in data.getCourses():
            if course.getCourseType() != 'TUT':
                continue
            sid = course.getSection().getId()
            b1_id = f"{sid} (B1)"
            b2_id = f"{sid} (B2)"

            for batch_id in [b1_id, b2_id]:
                placed = False

                def try_tut_slot(s1, relax_now=False):
                    nonlocal placed, class_id
                    fixed_prefixes = Section.fixed_days.get(sid)
                    if fixed_prefixes and get_day_prefix(s1.getId()) in fixed_prefixes:
                        return False
                    if data.isSlotBlocked(s1.getId(), sid, course.getCourseType()):
                        return False
                    if s1.getId() in assigned_slots:
                        return False

                    # Avoid placing the same TUT in consecutive teaching periods.
                    if _has_adjacent_same_course(classes, course.getId(), batch_id, s1):
                        return False
                    same_day_indices = [
                        s.getIndex()
                        for cls2 in classes
                        for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                        if cls2.getSection().getId() == batch_id and s.getId()[:-1] == s1.getId()[:-1]
                    ]
                    if same_day_indices and all(abs(s1.getIndex() - idx) > 1 for idx in same_day_indices):
                        return False
                    possible_instructors = [
                        i for i in course.getInstructors()
                        if not data.isInstructorUnavailable(i.getId(), s1.getId())
                    ]
                    if not possible_instructors:
                        return False
                    instructor = rnd.choice(possible_instructors)
                    instructor_busy = any(
                        s1.getId() in (s.getId() if isinstance(s, Slots) else "") and
                        cls.getInstructor().getId() == instructor.getId()
                        for cls in classes if cls.getSlot()
                        for s in (cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),))
                    )
                    section_busy = any(
                        s1.getId() in (s.getId() if isinstance(s, Slots) else "") and
                        cls.getSection().getId() == batch_id
                        for cls in classes if cls.getSlot()
                        for s in (cls.getSlot() if isinstance(cls.getSlot(), tuple) else (cls.getSlot(),))
                    )
                    if instructor_busy or section_busy:
                        return False
                    if not is_slot_assignable(classes, sid, instructor.getId(), s1, relaxed=relax_now):
                        return False
                    day_prefix = s1.getId()[:-1]
                    _batches_tut = _get_batches_count(data, sid)
                    valid_rooms = [room for room in data.getClassrooms() if day_prefix in room_day_prefix(room)]
                    # Single-batch overflow: use lab rooms for TUT if classrooms full
                    if not valid_rooms and _batches_tut < 2:
                        valid_rooms = [room for room in data.getLabRooms() if day_prefix in room_day_prefix(room)]
                    if not valid_rooms:
                        return False
                    cls = Class(class_id, course)
                    cls.setInstructor(instructor)
                    cls.setSection(Section(batch_id))
                    cls.setClassroom(rnd.choice(valid_rooms))
                    cls.setSlot(s1)
                    classes.append(cls)
                    assigned_slots.add(s1.getId())
                    class_id += 1
                    placed = True
                    return True

                slot_order = list(sorted(data.getSlots(), key=lambda s: s.getIndex()))
                rnd.shuffle(slot_order)
                for s1 in slot_order:
                    if try_tut_slot(s1, relax_now=False):
                        break
                if not placed:
                    for attempt in range(TUT_RANDOM_ATTEMPTS):
                        s1 = rnd.choice(data.getSlots())
                        relax_now = attempt > (TUT_RANDOM_ATTEMPTS // 2)
                        if try_tut_slot(s1, relax_now=relax_now):
                            break

        # THEORY ELECTIVES processing
        elective_theory_courses = [c for c in data.getCourses() if c.getCourseType() not in ['L', 'TUT'] and is_course_elective(c)]
        elective_theory_groups = defaultdict(list)
        for c in elective_theory_courses:
            grp_key = get_elective_theory_group_key(c)
            elective_theory_groups[grp_key].append(c)

        section_day_counts = {}
        for grp_key, block_courses in elective_theory_groups.items():
            if not block_courses: continue
            max_hours = max(c.getHoursPerWeek() for c in block_courses)
            hours_remaining = max_hours
            attempts = 0
            # Elective theory groups need extra attempts: they must satisfy ALL parallel
            # sections simultaneously at one slot → harder than single-section theory.
            MAX_ATTEMPTS = max(THEORY_INIT_MAX_ATTEMPTS, 1200)
            
            slot_base = list(sorted(data.getSlots(), key=lambda s: s.getIndex()))
            
            while hours_remaining > 0 and attempts < MAX_ATTEMPTS:
                attempts += 1
                slot_scan = slot_base[:]
                rnd.shuffle(slot_scan)
                
                for s1 in slot_scan:
                    s_day = s1.getId()[:-1]
                    all_good = True
                    selected_instructors = []
                    
                    for course in block_courses:
                        sid = course.getSection().getId()
                        fixed_prefixes = Section.fixed_days.get(sid)
                        if fixed_prefixes and get_day_prefix(s1.getId()) in fixed_prefixes:
                            all_good = False; break
                        if s1.getId() in data.getBlockedSlots(sid):
                            all_good = False; break
                        if data.isSlotBlocked(s1.getId(), sid, course.getCourseType()):
                            all_good = False; break
                        if _has_adjacent_same_course(classes, course.getId(), sid, s1):
                            all_good = False; break
                        
                        section_day_counts.setdefault(sid, {})
                        if section_day_counts[sid].get(s_day, 0) >= 6:
                            all_good = False; break
                    
                    if not all_good: continue
                    
                    day_prefix = s1.getId()[:-1]
                    combined_rooms = data.getClassrooms() + data.getLabRooms()
                    used_rooms = {
                        cls2.getClassroom().getId()
                        for cls2 in classes
                        if cls2.getSlot() is not None and cls2.getClassroom() is not None
                        and any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                    }
                    avail_rooms = [r for r in combined_rooms if day_prefix in room_day_prefix(r) and r.getId() not in used_rooms]
                    unique_subjects = list(dict.fromkeys(get_elective_base_name(c) for c in block_courses))
                    if len(avail_rooms) < len(unique_subjects):
                        continue
                        
                    # Instructors busy in NON-elective classes at this slot
                    non_elec_busy_insts = {
                        cls2.getInstructor().getId()
                        for cls2 in classes
                        if cls2.getSlot() is not None and cls2.getInstructor() is not None
                        and not is_course_elective(cls2.getCourse())
                        and any(s.getId() == s1.getId() for s in
                            (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()]))
                    }
                    
                    subj_to_inst = {}
                    subj_to_room = {}
                    
                    for idx, subj in enumerate(unique_subjects):
                        subj_to_room[subj] = avail_rooms[idx]
                        
                        subj_courses = [c for c in block_courses if get_elective_base_name(c) == subj]
                        course = subj_courses[0]
                        sid = course.getSection().getId()
                        
                        possible_instructors = [
                            inst for inst in course.getInstructors()
                            if not data.isInstructorUnavailable(inst.getId(), s1.getId())
                        ]

                        best_inst = None
                        for inst in possible_instructors:
                            if inst.getId() in non_elec_busy_insts:
                                continue
                            if inst.getId() in [i.getId() for i in subj_to_inst.values()]:
                                continue
                            # Same instructor teaches parallel sections at the same slot (shared lecture).
                            if is_slot_assignable(classes, sid, inst.getId(), s1, max_section_daily=8, max_faculty_daily=6, relaxed=True):
                                best_inst = inst
                                break

                        if not best_inst:
                            all_good = False
                            break
                        subj_to_inst[subj] = best_inst
                        
                    if not all_good:
                        continue
                        
                    for course in block_courses:
                        cls = Class(class_id, course)
                        cls.setSection(course.getSection())
                        cls.setSlot(s1)
                        subj = get_elective_base_name(course)
                        cls.setInstructor(subj_to_inst[subj])
                        cls.setClassroom(subj_to_room[subj])
                        
                        sid = course.getSection().getId()
                        assigned_slots.add(s1.getId())
                        section_day_counts[sid][s_day] = section_day_counts[sid].get(s_day, 0) + 1
                        classes.append(cls)
                        class_id += 1
                        
                    hours_remaining -= 1
                    break

        # THEORY processing
        section_day_subjects = {}
        slot_base = list(sorted(data.getSlots(), key=lambda s: s.getIndex()))
        for course in data.getCourses():
            if course.getCourseType() in ['L', 'TUT'] or is_course_elective(course):
                continue
            sid = course.getSection().getId()
            hours_remaining = course.getHoursPerWeek()
            MAX_ATTEMPTS = THEORY_INIT_MAX_ATTEMPTS
            attempts = 0
            while hours_remaining > 0 and attempts < MAX_ATTEMPTS:
                attempts += 1
                cls = Class(class_id, course)
                cls.setSection(course.getSection())
                placed = False

                relax_same_subject = attempts > max(200, MAX_ATTEMPTS * 2 // 10)
                relax_gap = attempts > max(150, MAX_ATTEMPTS // 5)
                relax_daily_limit = attempts > max(300, MAX_ATTEMPTS * 3 // 10)

                slot_scan = slot_base[:]
                rnd.shuffle(slot_scan)
                for s1 in slot_scan:
                    s_day = s1.getId()[:-1]
                    fixed_prefixes = Section.fixed_days.get(sid)
                    if fixed_prefixes and get_day_prefix(s1.getId()) in fixed_prefixes:
                        continue
                                    
                    if s1.getId() in data.getBlockedSlots(sid):
                        continue
                    
                    if data.isSlotBlocked(s1.getId(), sid, course.getCourseType()):
                        continue

                    # Avoid placing the same subject in consecutive teaching periods.
                    if _has_adjacent_same_course(classes, course.getId(), sid, s1):
                        continue

                    if not relax_same_subject and course.getId() in section_day_subjects.get(sid, {}).get(s_day, set()):
                        continue

                    section_all_ids = [sid, f"{sid} (B1)", f"{sid} (B2)"]
                    section_day_counts.setdefault(sid, {})
                    occupied_indices_today = [
                        s.getIndex()
                        for cls2 in classes
                        for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])
                        if cls2.getSection().getId() in section_all_ids and s.getId()[:-1] == s1.getId()[:-1]
                    ]

                    if not relax_gap and occupied_indices_today:
                        if all(abs(s1.getIndex() - idx) > 1 for idx in occupied_indices_today):
                            continue

                    if not relax_daily_limit and section_day_counts[sid].get(s_day, 0) >= 6:
                        continue

                    possible_instructors = [
                        i for i in course.getInstructors()
                        if not data.isInstructorUnavailable(i.getId(), s1.getId())
                    ]
                    if not possible_instructors:
                        continue

                    instructor_busy = any(
                        cls2.getSlot() is not None and
                        any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])) and
                        cls2.getInstructor().getId() in [i.getId() for i in possible_instructors]
                        for cls2 in classes
                    )
                    section_busy = any(
                        cls2.getSlot() is not None and
                        any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])) and
                        (
                            cls2.getSection().getId() == sid or
                            cls2.getSection().getId() == f"{sid} (B1)" or
                            cls2.getSection().getId() == f"{sid} (B2)"
                        )
                        for cls2 in classes
                    )
                    if instructor_busy or section_busy:
                        continue

                    selected_instructor = None
                    for inst in possible_instructors:
                        if is_slot_assignable(classes, sid, inst.getId(), s1, max_section_daily=8, max_faculty_daily=5, relaxed=relax_gap):
                            selected_instructor = inst
                            break
                    if selected_instructor is None:
                        continue

                    day_prefix = s1.getId()[:-1]
                    _batches_t = _get_batches_count(data, sid)
                    _base_pool = data.getClassrooms() + data.getLabRooms() if course.getId() == "DEPT_ELEC" else data.getClassrooms()
                    def _free_theory_rooms(pool):
                        return [
                            room for room in pool
                            if day_prefix in room_day_prefix(room) and not any(
                                cls2.getSlot() is not None and
                                any(s.getId() == s1.getId() for s in (cls2.getSlot() if isinstance(cls2.getSlot(), tuple) else [cls2.getSlot()])) and
                                cls2.getClassroom().getId() == room.getId()
                                for cls2 in classes
                            )
                        ]
                    valid_rooms = _free_theory_rooms(_base_pool)
                    # Single-batch overflow: use lab rooms for theory if classrooms full
                    if not valid_rooms and _batches_t < 2 and course.getId() != "DEPT_ELEC":
                        valid_rooms = _free_theory_rooms(data.getLabRooms())
                    if not valid_rooms:
                        continue

                    cls.setSlot(s1)
                    cls.setInstructor(selected_instructor)
                    cls.setClassroom(rnd.choice(valid_rooms))
                    section_day_subjects.setdefault(sid, {}).setdefault(s_day, set()).add(course.getId())
                    # Fix: do NOT add to global assigned_slots — theory conflict detection
                    # is handled by instructor_busy + section_busy checks on `classes`.
                    # Adding here wrongly prevents other sections from using the same slot.
                    section_day_counts[sid][s_day] = section_day_counts[sid].get(s_day, 0) + 1
                    hours_remaining -= 1
                    placed = True
                    break

                if placed:
                    classes.append(cls)
                    class_id += 1
                elif attempts == MAX_ATTEMPTS:
                    break

        self.classes = classes
        self.numClashes = self.calculateClashes()
        self.fitness = self.calculateFitness()
        return self

    def getClasses(self): return self.classes
    
    def calculateClashes(self):
        clashes = 0
        for i in range(len(self.classes)):
            for j in range(i + 1, len(self.classes)):
                c1, c2 = self.classes[i], self.classes[j]
                if c1.getSlot() is None or c2.getSlot() is None:
                    continue
                s1 = c1.getSlot() if isinstance(c1.getSlot(), tuple) else (c1.getSlot(),)
                s2 = c2.getSlot() if isinstance(c2.getSlot(), tuple) else (c2.getSlot(),)
                if any(x is not None and y is not None and x == y for x in s1 for y in s2):
                    both_elec = is_course_elective(c1.getCourse()) and is_course_elective(c2.getCourse())
                    same_elec_subj = (both_elec and
                        get_elective_base_name(c1.getCourse()) == get_elective_base_name(c2.getCourse()))
                    if c1.getInstructor() == c2.getInstructor():
                        # Same instructor teaching same elective subject to parallel sections = shared lecture, not a conflict
                        if not same_elec_subj:
                            clashes += 1
                    elif c1.getClassroom() == c2.getClassroom():
                        clashes += 1
                    elif c1.getSection() == c2.getSection():
                        # Two electives for same section at same slot = student picks one, not a conflict
                        if not both_elec:
                            clashes += 1
        return clashes

    def calculateFitness(self):
        return 1 / (1 + self.calculateClashes())

    def getFitness(self): return self.fitness
    def getConflicts(self): return self.numClashes

    def crossover(self, other, data):
        child = Individual()
        sections = [s.getId() for s in data.getSections()]
        p1_secs = set(rnd.sample(sections, k=max(1, len(sections)//2)))
        new_classes = []
        cid = 0
        for c in self.getClasses():
            s_id = c.getSection().getId()
            base_s = s_id.split(" (B")[0]
            if s_id in p1_secs or base_s in p1_secs:
                cc = Class(cid, c.getCourse())
                cc.setSection(c.getSection())
                cc.setInstructor(c.getInstructor())
                cc.setSlot(c.getSlot())
                cc.setClassroom(c.getClassroom())
                if getattr(c, '_manual_fixed', False): cc._manual_fixed = True
                new_classes.append(cc)
                cid += 1
        for c in other.getClasses():
            s_id = c.getSection().getId()
            base_s = s_id.split(" (B")[0]
            if s_id not in p1_secs and base_s not in p1_secs:
                cc = Class(cid, c.getCourse())
                cc.setSection(c.getSection())
                cc.setInstructor(c.getInstructor())
                cc.setSlot(c.getSlot())
                cc.setClassroom(c.getClassroom())
                if getattr(c, '_manual_fixed', False): cc._manual_fixed = True
                new_classes.append(cc)
                cid += 1
        
        assigned_instructors = set()
        assigned_rooms = set()
        assigned_sections = set()
        to_keep = []
        for c in new_classes:
            if getattr(c, '_manual_fixed', False):
                to_keep.append(c)
                if c.getSlot():
                    for s in (c.getSlot() if isinstance(c.getSlot(), tuple) else (c.getSlot(),)):
                        assigned_instructors.add((c.getInstructor().getId(), s.getId()))
                        if c.getClassroom():
                            assigned_rooms.add((c.getClassroom().getId(), s.getId()))
                        if c.getSection():
                            assigned_sections.add((c.getSection().getId(), s.getId()))
                continue
            if c.getSlot():
                slots = c.getSlot() if isinstance(c.getSlot(), tuple) else (c.getSlot(),)
                conflict = False
                for s in slots:
                    # Allow same instructor+slot for elective courses of the same subject (shared lecture)
                    if (c.getInstructor().getId(), s.getId()) in assigned_instructors:
                        if not is_course_elective(c.getCourse()):
                            conflict = True; break
                        # It's elective - only conflict if a NON-elective or DIFFERENT elective subject
                        # already holds that instructor slot. Check by seeing if an elective same-subject
                        # class already placed it (allowed) vs anything else (conflict).
                        already_placed_same_subj = any(
                            getattr(prev, '_elec_subj', None) == get_elective_base_name(c.getCourse())
                            and prev.getInstructor().getId() == c.getInstructor().getId()
                            and prev.getSlot() is not None
                            and any(ps.getId() == s.getId() for ps in (prev.getSlot() if isinstance(prev.getSlot(), tuple) else (prev.getSlot(),)))
                            for prev in to_keep
                        )
                        if not already_placed_same_subj:
                            conflict = True; break
                    if c.getClassroom() and (c.getClassroom().getId(), s.getId()) in assigned_rooms:
                        conflict = True
                        break
                    if c.getSection() and (c.getSection().getId(), s.getId()) in assigned_sections:
                        if not is_course_elective(c.getCourse()):
                            conflict = True; break
                if conflict: continue
                for s in slots:
                    if not is_course_elective(c.getCourse()):
                        assigned_instructors.add((c.getInstructor().getId(), s.getId()))
                    else:
                        # For electives: mark the instructor slot only if not same-subject (to allow parallel sections)
                        c._elec_subj = get_elective_base_name(c.getCourse())
                        assigned_instructors.add((c.getInstructor().getId(), s.getId()))
                    if c.getClassroom():
                        assigned_rooms.add((c.getClassroom().getId(), s.getId()))
                    if c.getSection() and not is_course_elective(c.getCourse()):
                        assigned_sections.add((c.getSection().getId(), s.getId()))
            to_keep.append(c)
        child.classes = to_keep
        return child

    def mutate(self, mutation_rate=0.03):
        to_keep = []
        mutated = False
        for c in self.classes:
            if getattr(c, '_manual_fixed', False):
                to_keep.append(c)
            elif rnd.random() < mutation_rate:
                mutated = True
            else:
                to_keep.append(c)
        self.classes = to_keep
        return mutated

class Population:
    def __init__(self, size, data):
        self._schedules = [Individual().initialize(data) for _ in range(size)]
    def getSchedules(self): return self._schedules

# Flask Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'excel_file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['excel_file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and file.filename.endswith(('.xlsx', '.xls')):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        eta = estimate_generation_time(filepath, original_filename=file.filename)
        return jsonify({
            'message': 'File uploaded successfully',
            'filepath': filepath,
            'filename': filename,
            'time_estimate': eta,
        }), 200
    
    return jsonify({'error': 'Invalid file format. Please upload Excel file.'}), 400

@app.route('/generate_timetable', methods=['POST'])
def generate_timetable():
    try:
        t0 = time.perf_counter()
        data_input = request.json
        excel_path = data_input.get('excel_path')
        classrooms = data_input.get('classrooms', [])
        lab_rooms = data_input.get('lab_rooms', [])
        fixed_slots = data_input.get('fixed_slots', {})
        manual_allocations = data_input.get('manual_allocations', [])
        
        if not excel_path or not os.path.exists(excel_path):
            return jsonify({'error': 'Excel file not found'}), 400
        
        # Instructor unavailable weekdays (including visiting faculty) come only from
        # Excel Sheet 1 FixedDay column — see parse_instructor_fixed_days_from_sheet1 in ModifiedInput.

        # Create modified Input class
        data = ModifiedInput(
            excel_path,
            classrooms,
            lab_rooms,
            fixed_slots,
            manual_allocations_data=manual_allocations,
            visiting_constraints_data=[]
        )
        
        pop_size = max(1, min(WEB_SCHEDULE_POPULATION, 8))
        target_accuracy = max(0.0, min(100.0, float(os.environ.get("TIMETABLE_TARGET_ACCURACY", "93"))))
        boost_trials = max(0, int(os.environ.get("TIMETABLE_BOOST_TRIALS", "8")))
        population = Population(pop_size, data)
        schedules = population.getSchedules()
        # Apply double repair to every individual so all population members start strong
        for ind in schedules:
            repair_individual_assignments(ind, data)
            repair_individual_assignments(ind, data)
        best_schedule = max(schedules, key=lambda s: schedule_selection_key(s, data))

        inject_manual_allocation_classes(best_schedule, data, manual_allocations)
        if manual_allocations:
            sanitize_schedule_after_manual(best_schedule, data)
            repair_individual_assignments(best_schedule, data)

        # Up to 4 repair passes before entering GA — stops early if accuracy is 100%
        for _ in range(4):
            analytics_post = compute_schedule_analytics(best_schedule, data)
            if (analytics_post.get("assignment", {}).get("missing_slot_hours", 0) or 0) == 0:
                break
            repair_individual_assignments(best_schedule, data)
        analytics_post = compute_schedule_analytics(best_schedule, data)

        # Genetic Algorithm Evolution Loop
        generations = boost_trials + 4 # convert boost trials into GA generations
        schedules_tried_total = pop_size
        
        if generations > 0 and pop_size > 1:
            for gen in range(generations):
                # Rank population by fitness
                schedules.sort(key=lambda s: schedule_selection_key(s, data), reverse=True)
                
                # Elitism: retain top 50%
                elite_count = max(1, pop_size // 2)
                next_gen = schedules[:elite_count]
                
                while len(next_gen) < pop_size:
                    p1 = rnd.choice(schedules[:elite_count])
                    p2 = rnd.choice(schedules[:elite_count])
                    child = p1.crossover(p2, data)
                    
                    # Lower mutation rate = preserve good gene combos from crossover
                    if child.mutate(0.02):
                        pass # ensure we still repair
                    # Repair missing spots dynamically dropped by mutation or conflicting crossover
                    repair_individual_assignments(child, data)
                    # Second repair pass on child for tighter fill
                    repair_individual_assignments(child, data)
                        
                    inject_manual_allocation_classes(child, data, manual_allocations)
                    if manual_allocations:
                        try:
                            sanitize_schedule_after_manual(child, data)
                        except NameError:
                            pass # if sanitize missing, ignore
                        repair_individual_assignments(child, data)
                        
                    child.numClashes = child.calculateClashes()
                    child.fitness = child.calculateFitness()
                    next_gen.append(child)
                    schedules_tried_total += 1
                
                schedules = next_gen
                best_schedule = max(schedules, key=lambda s: schedule_selection_key(s, data))
                
                # Update analytics to check if target reached
                analytics_post = compute_schedule_analytics(best_schedule, data)
                if (analytics_post.get("accuracy_percent", 0) or 0) >= target_accuracy and best_schedule.getConflicts() == 0:
                    break
        
        # Final aggressive repair on winner to squeeze last missing hours
        # Run 4 passes — each pass uses fresh randomised slot ordering so can
        # fill slots that previous passes missed due to ordering bad luck.
        for _ in range(4):
            analytics_check = compute_schedule_analytics(best_schedule, data)
            if (analytics_check.get("assignment", {}).get("missing_slot_hours", 0) or 0) == 0:
                break
            repair_individual_assignments(best_schedule, data)

        pop_size = schedules_tried_total

        elapsed = round(time.perf_counter() - t0, 2)

        # Create response with timetable data
        timetable_data = {
            'sections': {},
            'faculty': {},
            'rooms': {},
            'stats': {
                'total_classes': len(best_schedule.getClasses()),
                'conflicts': best_schedule.getConflicts(),
                'fitness': best_schedule.getFitness(),
                'generation_seconds': elapsed,
                'schedules_tried': pop_size,
            },
            'analytics': compute_schedule_analytics(best_schedule, data)
        }
        
        # Generate section timetables
        for section in data.getSections():
            timetable_data['sections'][section.getId()] = generate_section_data(
                best_schedule, section.getId(), data.getSlots()
            )
        
        # Store data globally for download
        app.config['LAST_SCHEDULE'] = best_schedule
        app.config['LAST_DATA'] = data

        old_tok = app.config.get("LAST_DOWNLOAD_TOKEN")
        if old_tok:
            for p in (_zip_path_for_token(old_tok), _pdf_path_for_token(old_tok)):
                if os.path.isfile(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass

        download_token = uuid.uuid4().hex
        zip_buf = build_timetables_zip_buffer(best_schedule, data)
        pdf_buf = build_analytics_pdf(best_schedule, data)
        zip_path = _zip_path_for_token(download_token)
        pdf_path = _pdf_path_for_token(download_token)
        with open(zip_path, "wb") as f:
            f.write(zip_buf.getvalue())
        with open(pdf_path, "wb") as f:
            f.write(pdf_buf.getvalue())
        app.config["LAST_DOWNLOAD_TOKEN"] = download_token

        return jsonify({
            'message': 'Timetable generated successfully',
            'data': sanitize_for_json(timetable_data),
            'download_token': download_token,
        }), 200
        
    except Exception as e:
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/download_excel', methods=['POST', 'GET'])
def download_excel():
    try:
        raw = request.args.get("token")
        if not raw and request.method == "POST":
            body = request.get_json(silent=True) or {}
            raw = body.get("token")
        token = _safe_download_token(raw)
        if token:
            zpath = _zip_path_for_token(token)
            if os.path.isfile(zpath):
                with open(zpath, "rb") as zf:
                    zip_bytes = zf.read()
                return send_file(
                    io.BytesIO(zip_bytes),
                    as_attachment=True,
                    download_name="timetables.zip",
                    mimetype="application/zip",
                )

        best_schedule = app.config.get('LAST_SCHEDULE')
        data = app.config.get('LAST_DATA')

        if not best_schedule or not data:
            return jsonify({'error': 'No timetable data available. Please generate a timetable first.'}), 400

        zip_buffer = build_timetables_zip_buffer(best_schedule, data)
        return send_file(
            zip_buffer,
            as_attachment=True,
            download_name='timetables.zip',
            mimetype='application/zip',
        )

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route("/download_analytics_pdf", methods=["POST", "GET"])
def download_analytics_pdf():
    try:
        raw = request.args.get("token")
        if not raw and request.method == "POST":
            body = request.get_json(silent=True) or {}
            raw = body.get("token")
        token = _safe_download_token(raw)
        if token:
            ppath = _pdf_path_for_token(token)
            if os.path.isfile(ppath):
                with open(ppath, "rb") as pf:
                    pdf_bytes = pf.read()
                return send_file(
                    io.BytesIO(pdf_bytes),
                    as_attachment=True,
                    download_name="timetable_analytics.pdf",
                    mimetype="application/pdf",
                )

        best_schedule = app.config.get("LAST_SCHEDULE")
        data = app.config.get("LAST_DATA")
        if not best_schedule or not data:
            return jsonify({"error": "No timetable data available. Please generate a timetable first."}), 400
        pdf_buffer = build_analytics_pdf(best_schedule, data)
        return send_file(
            pdf_buffer,
            as_attachment=True,
            download_name="timetable_analytics.pdf",
            mimetype="application/pdf",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def generate_section_data(schedule, section_id, slots):
    day_map = [('Th', 'Thursday'), ('M', 'Monday'), ('T', 'Tuesday'), ('W', 'Wednesday'), ('F', 'Friday')]
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    time_order = sorted(set(slot.getTime() for slot in slots),
                       key=lambda t: int(t.split(':')[0]) * 60 + int(t.split(':')[1]))
    
    timetable = {day: {time: [] for time in time_order} for day in day_order}
    
    for cls in schedule.getClasses():
        if not (cls.getSection().getId() == section_id or 
                cls.getSection().getId().startswith(section_id + " (")):
            continue
            
        slots_for_class = cls.getSlot()
        if slots_for_class is None:
            continue
            
        if not isinstance(slots_for_class, tuple):
            slots_for_class = (slots_for_class,)
            
        for slot in slots_for_class:
            slot_time = slot.getTime()
            for prefix, day in day_map:
                if slot.getId().startswith(prefix):
                    batch_label = ""
                    if "B1" in cls.getSection().getId():
                        batch_label = " [B1]"
                    elif "B2" in cls.getSection().getId():
                        batch_label = " [B2]"
                    
                    pa = " [pre-assigned]" if getattr(cls, '_manual_fixed', False) else ""
                    content = f"{cls.getCourse().getName()} ({cls.getInstructor().getName()}){batch_label}{pa}"
                    if cls.getCourse().getCourseType() == "L":
                        content = " LAB " + content
                    
                    timetable[day][slot_time].append(content)
                    break
    
    return timetable

def generate_section_excel(schedule, section_id, slots, data=None):
    day_map = [('Th', 'Thursday'), ('M', 'Monday'), ('T', 'Tuesday'), ('W', 'Wednesday'), ('F', 'Friday')]
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    time_order = sorted(
        set(slot.getTime() for slot in slots),
        key=lambda t: int(t.split(':')[0]) * 60 + int(t.split(':')[1])
    )

    timetable = {time: {day: "" for day in day_order} for time in time_order}

    if data:
        for slot in slots:
            sid = slot.getId()
            if sid in data.getGlobalAllFixedSlots() or data.isSlotBlocked(sid, section_id, "T") or data.isSlotBlocked(sid, section_id, "L"):
                for prefix, day in day_map:
                    if sid.startswith(prefix):
                        timetable[slot.getTime()][day] = "Fixed Slot (Break) / Pre-assigned"

    for cls in schedule.getClasses():
        sec_id = cls.getSection().getId()
        if not (sec_id == section_id or sec_id.startswith(section_id + " (")):
            continue

        slots_for_class = cls.getSlot()
        if slots_for_class is None:
            continue
        if not isinstance(slots_for_class, tuple):
            slots_for_class = (slots_for_class,)

        batch_label = ""
        if "B1" in sec_id:
            batch_label = " [B1]"
        elif "B2" in sec_id:
            batch_label = " [B2]"

        pa = " [pre-assigned]" if getattr(cls, '_manual_fixed', False) else ""
        content = f"{cls.getCourse().getName()} ({cls.getInstructor().getName()}){batch_label}{pa}"
        if cls.getCourse().getCourseType() == "L":
            content = " LAB " + content

        for slot in slots_for_class:
            slot_id = slot.getId()
            slot_time = slot.getTime()
            for prefix, day in day_map:
                if slot_id.startswith(prefix):
                    if timetable[slot_time][day] and timetable[slot_time][day] != "Fixed Slot (Break) / Pre-assigned":
                        timetable[slot_time][day] += "\n" + content
                    else:
                        timetable[slot_time][day] = content
                    break

    df = pd.DataFrame.from_dict(timetable, orient="index")[day_order]
    df.index.name = "Time"

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=section_id)
    excel_buffer.seek(0)
    return excel_buffer

def generate_faculty_excel(schedule, instructor, slots, data=None):
    day_map = [('Th', 'Thursday'), ('M', 'Monday'), ('T', 'Tuesday'), ('W', 'Wednesday'), ('F', 'Friday')]
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    time_order = sorted(set(slot.getTime() for slot in slots),
                        key=lambda t: int(t.split(':')[0]) * 60 + int(t.split(':')[1]))

    timetable = {time: {day: "" for day in day_order} for time in time_order}

    if data:
        for slot in slots:
            sid = slot.getId()
            if sid in data.getGlobalAllFixedSlots() or data.isInstructorUnavailable(instructor.getId(), sid):
                for prefix, day in day_map:
                    if sid.startswith(prefix):
                        timetable[slot.getTime()][day] = "Fixed Slot (Break) / Pre-assigned"
                        break

    for cls in schedule.getClasses():
        if cls.getInstructor().getId() != instructor.getId():
            continue
        slots_for_class = cls.getSlot()
        if slots_for_class is None:
            continue
        if not isinstance(slots_for_class, tuple):
            slots_for_class = (slots_for_class,)
        pa = " [pre-assigned]" if getattr(cls, '_manual_fixed', False) else ""
        content = f"{cls.getCourse().getName()} ({cls.getSection().getId()}){pa}"
        for slot in slots_for_class:
            slot_id = slot.getId()
            slot_time = slot.getTime()
            for prefix, day in day_map:
                if slot_id.startswith(prefix):
                    if timetable[slot_time][day] and timetable[slot_time][day] != "Fixed Slot (Break) / Pre-assigned":
                        timetable[slot_time][day] += "\n" + content
                    else:
                        timetable[slot_time][day] = content
                    break

    df = pd.DataFrame.from_dict(timetable, orient="index")[day_order]
    df.index.name = "Time"
    
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=instructor.getName())
    excel_buffer.seek(0)
    return excel_buffer

def generate_room_excel(schedule, room, slots, data=None):
    day_map = [('Th', 'Thursday'), ('M', 'Monday'), ('T', 'Tuesday'), ('W', 'Wednesday'), ('F', 'Friday')]
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday']
    time_order = sorted(set(slot.getTime() for slot in slots),
                        key=lambda t: int(t.split(':')[0]) * 60 + int(t.split(':')[1]))

    timetable = {time: {day: "" for day in day_order} for time in time_order}

    if data:
        for slot in slots:
            sid = slot.getId()
            if sid in data.getGlobalAllFixedSlots() or (room.getId() in [r.getId() for r in data.getLabRooms()] and sid in data.getGlobalTheoryFixedSlots()) or (room.getId() in [r.getId() for r in data.getClassrooms()] and sid in data.getGlobalLabFixedSlots()):
                for prefix, day in day_map:
                    if sid.startswith(prefix):
                        timetable[slot.getTime()][day] = "Fixed Slot (Break) / Pre-assigned"
                        break

    for cls in schedule.getClasses():
        if cls.getClassroom().getId() != room.getId():
            continue
        slots_for_class = cls.getSlot()
        if slots_for_class is None:
            continue
        if not isinstance(slots_for_class, tuple):
            slots_for_class = (slots_for_class,)
        pa = " [pre-assigned]" if getattr(cls, '_manual_fixed', False) else ""
        content = f"{cls.getCourse().getName()} ({cls.getSection().getId()}){pa}"
        for slot in slots_for_class:
            slot_id = slot.getId()
            slot_time = slot.getTime()
            for prefix, day in day_map:
                if slot_id.startswith(prefix):
                    if timetable[slot_time][day] and timetable[slot_time][day] != "Fixed Slot (Break) / Pre-assigned":
                        timetable[slot_time][day] += "\n" + content
                    else:
                        timetable[slot_time][day] = content
                    break

    df = pd.DataFrame.from_dict(timetable, orient="index")[day_order]
    df.index.name = "Time"
    
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=room.getId())
    excel_buffer.seek(0)
    return excel_buffer

def build_timetables_zip_buffer(best_schedule, data):
    """Build ZIP bytes for all section, faculty, and room Excel exports."""
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zip_file:
        for section in data.getSections():
            excel_buffer = generate_section_excel(best_schedule, section.getId(), data.getSlots(), data)
            zip_file.writestr(f"{section.getId()}_timetable.xlsx", excel_buffer.getvalue())
        for instructor in data.getInstructors():
            excel_buffer = generate_faculty_excel(best_schedule, instructor, data.getSlots(), data)
            zip_file.writestr(f"{instructor.getName().replace(' ', '_')}_timetable.xlsx", excel_buffer.getvalue())
        for room in data.getClassrooms():
            excel_buffer = generate_room_excel(best_schedule, room, data.getSlots(), data)
            zip_file.writestr(f"Classroom_{room.getId()}_timetable.xlsx", excel_buffer.getvalue())
        for lab in data.getLabRooms():
            excel_buffer = generate_room_excel(best_schedule, lab, data.getSlots(), data)
            zip_file.writestr(f"Lab_{lab.getId()}_timetable.xlsx", excel_buffer.getvalue())
    zip_buffer.seek(0)
    return zip_buffer

if __name__ == '__main__':
    app.run(debug=True, port=5000, threaded=True)

