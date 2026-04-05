import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def box(ax, x, y, w, h, title, lines, fc, ec="#1f2937", fontsize=9):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.01",
        linewidth=1.2,
        edgecolor=ec,
        facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + 0.01, y + h - 0.02, title, fontsize=10, fontweight="bold", va="top", ha="left")
    ty = y + h - 0.05
    for ln in lines:
        ax.text(x + 0.012, ty, f"- {ln}", fontsize=fontsize, va="top", ha="left")
        ty -= 0.025


def arrow(ax, x1, y1, x2, y2, text=None, dashed=False):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="->",
        mutation_scale=12,
        lw=1.3,
        color="#334155",
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(arr)
    if text:
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my + 0.01, text, fontsize=8, ha="center", va="bottom", color="#334155")


def main():
    fig = plt.figure(figsize=(18, 10), dpi=170)
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        0.5,
        0.965,
        "IPD Timetable Generator - Detailed Architecture",
        ha="center",
        va="center",
        fontsize=20,
        fontweight="bold",
    )
    ax.text(
        0.5,
        0.94,
        "Flask + Constraint-based Scheduler + Analytics Exports",
        ha="center",
        va="center",
        fontsize=11,
        color="#475569",
    )

    # Colors
    c_runtime = "#dbeafe"  # blue
    c_solver = "#ccfbf1"   # teal
    c_output = "#fef3c7"   # amber
    c_config = "#ede9fe"   # violet

    # Zone 1
    box(
        ax,
        0.03,
        0.68,
        0.17,
        0.22,
        "Client / UI",
        [
            "templates/index.html",
            "Wizard: Upload -> Rooms -> Constraints -> Generate",
            "Analytics tab (Chart.js)",
            "Download buttons (ZIP / PDF)",
        ],
        c_runtime,
    )
    box(
        ax,
        0.03,
        0.52,
        0.17,
        0.12,
        "Browser Runtime",
        ["Fetch API", "JSON payloads", "Blob download handlers"],
        c_runtime,
    )

    # Zone 2
    box(
        ax,
        0.23,
        0.62,
        0.19,
        0.28,
        "Flask API Layer (app.py)",
        [
            "POST /upload",
            "POST /generate_timetable",
            "POST/GET /download_excel",
            "POST/GET /download_analytics_pdf",
            "Token-safe send_file for artifacts",
            "CORS enabled",
        ],
        c_runtime,
    )

    # Zone 3
    box(
        ax,
        0.45,
        0.73,
        0.2,
        0.17,
        "Input / Preprocessing",
        [
            "Read Excel sheets: Instructors, Sections, Courses",
            "Parse FixedDay + unavailable faculty days",
            "Parse fixed slots + manual allocations",
        ],
        c_runtime,
    )
    box(
        ax,
        0.45,
        0.53,
        0.2,
        0.16,
        "ModifiedInput Domain Model",
        [
            "Entities: Section, Course, Instructor, Classroom, Slots",
            "Blocked-slot maps (theory/lab)",
            "Required-hours trackers (raw total/type/course)",
        ],
        c_runtime,
    )

    # Zone 4 Scheduler
    box(
        ax,
        0.23,
        0.23,
        0.42,
        0.34,
        "Scheduling Engine Core",
        [
            "Population + Individual.initialize()",
            "Constraint checks: is_slot_assignable()",
            "Rules: <=4 continuous hrs, gap <=1 slot, off-day blocks",
            "Lab/day cap: <5 labs => 1 per day, >=5 labs => 2",
            "Repair passes: theory / TUT / lab pair repair",
            "Manual inject + sanitize + re-repair",
            "Selection key + optional boost retries",
        ],
        c_solver,
    )

    # Zone 5 Analytics
    box(
        ax,
        0.68,
        0.62,
        0.2,
        0.28,
        "Analytics Engine",
        [
            "compute_schedule_analytics()",
            "Accuracy = assigned / required",
            "Course-wise cap avoids false 100%",
            "Missing slot hours + utilization",
            "Faculty/section daily load datasets",
        ],
        c_solver,
    )

    # Zone 6 Outputs
    box(
        ax,
        0.68,
        0.33,
        0.2,
        0.24,
        "Export Builders",
        [
            "build_timetables_zip_buffer()",
            "build_analytics_pdf() (matplotlib)",
            "Generate section/faculty/room Excel",
            "Generate analytics PDF charts",
        ],
        c_output,
    )
    box(
        ax,
        0.68,
        0.17,
        0.2,
        0.11,
        "Artifact Storage",
        [
            "uploads/timetables_<token>.zip",
            "uploads/analytics_<token>.pdf",
        ],
        c_output,
    )

    # Config panel
    box(
        ax,
        0.9,
        0.52,
        0.09,
        0.38,
        "Config / Tuning",
        [
            "TIMETABLE_POPULATION",
            "TIMETABLE_TARGET_ACCURACY",
            "TIMETABLE_BOOST_TRIALS",
            "TIMETABLE_THOROUGH",
            "TIMETABLE_INIT_MAX_ATTEMPTS",
        ],
        c_config,
        fontsize=8,
    )

    # Arrows
    arrow(ax, 0.20, 0.79, 0.23, 0.79, "JSON / form-data")
    arrow(ax, 0.20, 0.57, 0.23, 0.64, "download requests")
    arrow(ax, 0.42, 0.78, 0.45, 0.81, "upload/parse")
    arrow(ax, 0.55, 0.73, 0.55, 0.69, "domain objects")
    arrow(ax, 0.55, 0.53, 0.46, 0.57, "constraints + entities")
    arrow(ax, 0.65, 0.45, 0.68, 0.72, "schedule object")
    arrow(ax, 0.65, 0.38, 0.68, 0.45, "export inputs")
    arrow(ax, 0.78, 0.62, 0.78, 0.57, "analytics payload")
    arrow(ax, 0.78, 0.33, 0.78, 0.28, "persist files")
    arrow(ax, 0.68, 0.22, 0.42, 0.62, "ZIP/PDF responses")
    arrow(ax, 0.42, 0.64, 0.20, 0.62, "analytics JSON")
    arrow(ax, 0.94, 0.52, 0.56, 0.40, "influences solver behavior", dashed=True)

    # Legend
    ax.text(0.03, 0.08, "Legend:", fontsize=10, fontweight="bold", ha="left")
    ax.text(0.10, 0.08, "Blue = runtime/services", fontsize=9, color="#1e3a8a")
    ax.text(0.28, 0.08, "Teal = scheduler/analytics logic", fontsize=9, color="#0f766e")
    ax.text(0.50, 0.08, "Amber = outputs/artifacts", fontsize=9, color="#92400e")
    ax.text(0.68, 0.08, "Dashed arrows = optional boost retry path", fontsize=9, color="#475569")

    out_path = r"c:\Users\MIDHAT\OneDrive\Desktop\IPD\architecture-timetune-ipd-detailed.png"
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    print(out_path)


if __name__ == "__main__":
    main()

