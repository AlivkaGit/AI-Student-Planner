"""Deadline-aware study scheduling with optional rest days."""
from datetime import date, timedelta
from io import BytesIO
import pandas as pd

def build_schedule(tasks, hours_per_day, horizon, today=None, prefer_weekends=True):
    today = today or date.today()
    dates = [today + timedelta(days=i) for i in range(horizon)]
    capacity = {d: float(hours_per_day) for d in dates}
    assigned = {d: [] for d in dates}
    remaining = {t["id"]: float(t["hours"]) for t in tasks}
    # Schedule the earliest deadlines first; priority is used for ties.
    ordered = sorted(tasks, key=lambda t: (t["deadline"], -int(t.get("difficulty", 3))))
    for task in ordered:
        deadline = date.fromisoformat(task["deadline"])
        eligible = [d for d in dates if d <= deadline and capacity[d] >= 0.25]
        if deadline < today:
            eligible = [d for d in dates if capacity[d] >= 0.25]
        if not eligible:
            continue
        # Prefer spaced sessions and weekends off, while meeting deadlines.
        while remaining[task["id"]] > 0.001:
            options = [d for d in eligible if capacity[d] >= 0.25]
            if not options:
                break
            def score(d):
                used = float(hours_per_day) - capacity[d]
                weekend = d.weekday() >= 5
                # Weekend avoidance is soft: urgent work can still be placed there.
                penalty = 2.0 if prefer_weekends and weekend else 0.0
                return (penalty + used / max(float(hours_per_day), 0.5) * 2
                        + len(assigned[d]) * 0.35
                        + (0.12 if d == today else 0)
                        + (d - today).days * 0.012)
            chosen = min(options, key=score)
            # Study in sessions up to 2 hours, rather than filling every day.
            chunk = min(remaining[task["id"]], capacity[chosen], 2.0)
            if chunk < 0.25 and remaining[task["id"]] > chunk:
                capacity[chosen] = 0.0
                continue
            assigned[chosen].append((task, chunk))
            remaining[task["id"]] -= chunk
            capacity[chosen] -= chunk
    # Add short spaced reviews after the final study session of each completed task.
    # Reviews are suggestions, not proof that the student has forgotten anything.
    reviews = {d: [] for d in dates}
    for task in ordered:
        if remaining[task["id"]] > 0.001:
            continue
        studied = [d for d in dates if any(t["id"] == task["id"] for t, _ in assigned[d])]
        if not studied:
            continue
        finished = max(studied)
        deadline = date.fromisoformat(task["deadline"])
        # The plan may end before the deadline; do not schedule reviews beyond it.
        final_day = min(deadline, dates[-1])
        previous = finished
        for gap in (3, 7, 14, 21, 30):
            target = finished + timedelta(days=gap)
            if target > final_day:
                break
            candidates = [d for d in dates if previous < d <= final_day
                          and abs((d-target).days) <= 2 and capacity[d] >= 0.25]
            if not candidates:
                continue
            # Prefer a weekday, but a weekend review is better than no review.
            chosen = min(candidates, key=lambda d: (
                abs((d-target).days) * 2 + (2 if prefer_weekends and d.weekday() >= 5 else 0)
                + (float(hours_per_day)-capacity[d]) / max(float(hours_per_day), 0.5)))
            minutes = min(0.5 if gap >= 14 else 0.25, capacity[chosen])
            reviews[chosen].append((task, minutes))
            capacity[chosen] -= minutes
            previous = chosen
    rows = []
    weekdays = ["Понедельник", "Вторник", "Среда", "Четверг",
                "Пятница", "Суббота", "Воскресенье"]
    for d in dates:
        if not assigned[d] and not reviews[d]:
            rows.append({"Дата": d, "День": weekdays[d.weekday()], "Статус": "🌿 Отдых",
                         "Задание": "Свободный день", "Предмет": "", "Часов": 0.0, "Дедлайн": ""})
        else:
            for task, hours in assigned[d]:
                rows.append({"Дата": d, "День": d.strftime("%A"), "Статус": "📚 Учёба",
                             "Задание": task["name"], "Предмет": task["subject"],
                             "Часов": round(hours, 2), "Дедлайн": task["deadline"]})
        for task, hours in reviews[d]:
            rows.append({"Дата": d, "День": weekdays[d.weekday()], "Статус": "🔁 Повторение",
                         "Задание": "Повторение: " + task["name"],
                         "Предмет": task["subject"], "Часов": round(hours, 2),
                         "Дедлайн": task["deadline"]})
    return pd.DataFrame(rows), [t["name"] for t in tasks if remaining[t["id"]] > 0.001]

def export_excel(df):
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl", datetime_format="DD.MM.YYYY") as writer:
        output = df.copy()
        output["Дата"] = pd.to_datetime(output["Дата"])
        output.to_excel(writer, sheet_name="Учебный план", index=False, startrow=2)
        ws = writer.sheets["Учебный план"]
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(output.columns))
        title = ws.cell(1, 1, "🎓 МОЙ УЧЕБНЫЙ ПЛАН")
        title.font = Font(size=17, bold=True, color="FFFFFF")
        title.fill = PatternFill("solid", fgColor="162440")
        title.alignment = Alignment(horizontal="center")
        ws.row_dimensions[1].height = 34
        for cell in ws[3]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="274D79")
            cell.alignment = Alignment(horizontal="center")
        for row in ws.iter_rows(min_row=4):
            is_rest = row[2].value == "🌿 Отдых"
            is_review = row[2].value == "🔁 Повторение"
            bg = "DDF4E4" if is_rest else ("FFF0C8" if is_review else ("F1F5FA" if row[0].row % 2 == 0 else "FFFFFF"))
            for cell in row:
                cell.fill = PatternFill("solid", fgColor=bg)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            row[0].number_format = "DD.MM.YYYY"
            ws.row_dimensions[row[0].row].height = 25
        for i, width in enumerate([16, 17, 16, 35, 24, 12, 18], 1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:G{ws.max_row}"
    return buffer.getvalue()
