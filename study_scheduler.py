"""Deadline-aware learning plan: study, practice, spaced reviews and rest."""
from datetime import date, timedelta
from io import BytesIO
import math
import pandas as pd

WEEKDAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
REVIEW_MINUTES = {1: 10, 2: 15, 3: 20, 4: 30, 5: 45}
COLUMNS = ["Дата", "День", "Статус", "Задание", "Предмет", "Часов", "Дедлайн"]

def _deadline(task):
    return date.fromisoformat(str(task["deadline"]))

def _task_start(task, today):
    raw = task.get("start_date")
    return max(today, date.fromisoformat(str(raw))) if raw else today

def _add(rows, day, status, task, hours, title=None):
    rows.append({"Дата": day, "День": WEEKDAYS[day.weekday()], "Статус": status,
                 "Задание": title or task["name"], "Предмет": task["subject"],
                 "Часов": round(hours, 3), "Дедлайн": str(task["deadline"])})

def build_schedule(tasks, hours_per_day, horizon, today=None, prefer_weekends=True,
                   allow_overload=False, return_details=False, start_date=None, end_date=None, blocked_dates=None, daily_limits=None):
    """Build a best-effort schedule. Never exceed stated hours unless explicitly allowed.

    Task hours represent primary study, not reviews. Extra review time is reserved
    separately and may be omitted when deadlines or capacity make it impossible.
    """
    today = today or date.today()
    start_date = max(today, start_date or today)
    end_date = min(today + timedelta(days=horizon-1), end_date or today + timedelta(days=horizon-1))
    blocked_dates = set(blocked_dates or [])
    daily_limits = {str(k): float(v) for k, v in (daily_limits or {}).items()}
    def capacity(d):
        return 0.0 if d in blocked_dates else max(0.0, float(daily_limits.get(d.isoformat(), daily_limits.get(str(d.weekday()), hours_per_day))))
    dates = [start_date + timedelta(days=i) for i in range(max(0, (end_date-start_date).days+1))]
    workable = [d for d in dates if d not in blocked_dates]
    normal_limit = float(hours_per_day)
    if normal_limit <= 0 or horizon < 1:
        raise ValueError("Период и дневной лимит должны быть положительными")
    valid = [dict(t) for t in tasks if float(t.get("hours", 0)) > 0]
    for t in valid:
        t["difficulty"] = max(1, min(5, int(t.get("difficulty", 3))))
    ordered = sorted(valid, key=lambda t: (_deadline(t), -t["difficulty"], -float(t["hours"])))
    remaining = {t["id"]: float(t["hours"]) for t in ordered}
    warnings = []
    recommendations = []
    latest = dates[-1] if dates else start_date
    # Detect shortfalls in the cumulative workload due by each deadline.
    for deadline in sorted({_deadline(t) for t in ordered if _deadline(t) >= today}):
        due = [t for t in ordered if _deadline(t) <= deadline]
        available_days = sum(d <= deadline for d in workable)
        required = sum(float(t["hours"]) for t in due)
        if required > sum(capacity(d) for d in workable if d <= deadline) + 1e-6:
            needed = required / max(1, available_days)
            recommendations.append(
                f"До {deadline.isoformat()} нужно {required:g} ч изучения за {available_days} дн. "
                f"При лимите {normal_limit:g} ч/день это не помещается. "
                f"Минимум {needed:.1f} ч/день без повторений; "
                "можно разрешить интенсивный режим, перенести дедлайн или уменьшить объём.")
    for task in ordered:
        if _task_start(task, today) > _deadline(task):
            warnings.append(f"«{task['name']}»: начало позже дедлайна, занятие невозможно запланировать.")
    if any(_deadline(t) < today for t in ordered):
        warnings.append("Есть просроченные задания: для них невозможно выполнить исходный дедлайн.")
    # Overload is a conscious choice and is capped to avoid absurd schedules.
    if allow_overload:
        needed = max([normal_limit] + [
            sum(float(t["hours"]) for t in ordered if _deadline(t) <= deadline) /
            max(1, sum(d <= deadline for d in workable))
            for deadline in {_deadline(t) for t in ordered if _deadline(t) >= today}
        ])
        daily_limit = min(10.0, max(normal_limit, math.ceil(needed * 1.35 * 2) / 2))
        if daily_limit > normal_limit:
            warnings.append(f"Интенсивный режим: лимит повышен до {daily_limit:g} ч/день по вашему выбору.")
    else:
        daily_limit = max([normal_limit] + list(daily_limits.values()))
    used = {d: 0.0 for d in dates}
    rows = []
    # Work in chronological order. Difficult subjects get earlier starts,
    # but the cumulative demand of near deadlines controls urgency.
    for day in workable:
        available = min(daily_limit, capacity(day))
        # Avoid using the entire limit when there is enough slack.
        active = [t for t in ordered if remaining[t["id"]] > 0.001 and _task_start(t, today) <= day <= _deadline(t)]
        if not active:
            continue
        total_due = sum(remaining[t["id"]] for t in active)
        days_to_last = max(1, sum(day <= d <= min(latest, max(_deadline(t) for t in active)) for d in workable))
        average = total_due / days_to_last
        imminent = any(_deadline(t) <= day + timedelta(days=3) for t in active)
        weekend = day.weekday() >= 5
        if weekend and prefer_weekends and not imminent and average < daily_limit * .8:
            continue
        # Leave some slack on comfortable days, but use full capacity when necessary.
        budget = min(available, max(average * 1.15, min(normal_limit, 1.5)))
        if average >= daily_limit * .85:
            budget = available
        # Schedule tasks with deadline pressure and difficulty, and allow multiple
        # subjects per day. Keep study sessions under two hours per subject.
        visited = set()
        while budget > .0001:
            options = [t for t in active if remaining[t["id"]] > .001]
            if not options:
                break
            def urgency(t):
                days_left = max(1, (_deadline(t) - day).days + 1)
                demand = remaining[t["id"]] / days_left
                first_study_bonus = 0.8 if t["id"] not in visited and t["difficulty"] >= 4 else 0
                return (demand / max(daily_limit, .25) * 6
                        + t["difficulty"] * .5 + first_study_bonus
                        - (0.7 if t["id"] in visited else 0)
                        - max(0, days_left - 3) * .03)
            task = max(options, key=urgency)
            chunk = min(remaining[task["id"]], budget)
            if chunk < .0001:
                break
            _add(rows, day, "📚 Изучение", task, chunk)
            remaining[task["id"]] -= chunk
            budget -= chunk
            used[day] += chunk
            visited.add(task["id"])
            active = [t for t in active if remaining[t["id"]] > .001]
    # Schedule reviews of studied material, including unfinished long topics.
    # The date is relative to the first actual study session, so difficult
    # one-hour tasks still receive review opportunities before the deadline.
    for task in ordered:
        sessions = sorted({r["Дата"] for r in rows
                           if r["Статус"] == "📚 Изучение" and r["Задание"] == task["name"]
                           and r["Предмет"] == task["subject"]})
        if not sessions:
            continue
        deadline = min(_deadline(task), latest)
        first = sessions[0]
        difficulty = task["difficulty"]
        gaps = (1, 3, 6, 10, 15, 21) if difficulty >= 4 else (
            (2, 6, 13, 21) if difficulty == 3 else (3, 10, 21))
        for gap in gaps:
            target = first + timedelta(days=gap)
            if target > deadline:
                continue
            duration = REVIEW_MINUTES[difficulty] / 60
            # Review must not displace primary work or exceed capacity.
            choices = [d for d in dates if first < d <= deadline
                       and d not in blocked_dates
                       and abs((d-target).days) <= 2
                       and used[d] + duration <= min(daily_limit, capacity(d)) + 1e-8]
            if not choices:
                continue
            chosen = min(choices, key=lambda d: (
                abs((d-target).days) * 3
                + (1.5 if prefer_weekends and d.weekday() >= 5 else 0)
                + used[d] / daily_limit))
            if any(r["Дата"] == chosen and r["Статус"] == "🔁 Повторение"
                   and r["Задание"] == "Повторение: " + task["name"] for r in rows):
                continue
            _add(rows, chosen, "🔁 Повторение", task, duration,
                 "Повторение: " + task["name"])
            used[chosen] += duration
    # Merge multiple study sessions of the same subject on one day.
    merged = {}
    for row in rows:
        key = (row["Дата"], row["Статус"], row["Задание"], row["Предмет"])
        if key in merged:
            merged[key]["Часов"] = round(merged[key]["Часов"] + row["Часов"], 3)
        else:
            merged[key] = row.copy()
    rows = list(merged.values())
    for day in dates:
        if not any(r["Дата"] == day for r in rows):
            blocked = day in blocked_dates
            rows.append({"Дата": day, "День": WEEKDAYS[day.weekday()],
                         "Статус": "⛔ Недоступен" if blocked else "🌿 Отдых",
                         "Задание": "Нет занятий (занятой день)" if blocked else "Свободный день",
                         "Предмет": "", "Часов": 0., "Дедлайн": ""})
    rows.sort(key=lambda r: (r["Дата"], 0 if r["Статус"] == "📚 Изучение" else 1))
    unplanned = [t["name"] for t in ordered if remaining[t["id"]] > .001]
    if not workable and ordered:
        warnings.append("В выбранном периоде нет доступных дней для занятий.")
    if unplanned:
        warnings.append("Не удалось разместить все часы изучения: " + ", ".join(unplanned))
    details = {"warnings": warnings, "recommendations": recommendations,
               "daily_limit": daily_limit, "unplanned_hours": round(sum(remaining.values()), 2)}
    result = pd.DataFrame(rows, columns=COLUMNS)
    return (result, unplanned, details) if return_details else (result, unplanned)

def export_excel(df):
    from openpyxl.styles import Alignment, Font, PatternFill, Border, Side
    from openpyxl.utils import get_column_letter
    buffer = BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl", datetime_format="DD.MM.YYYY") as writer:
        output = df.copy()
        output["Дата"] = pd.to_datetime(output["Дата"])
        output.to_excel(writer, sheet_name="Учебный план", index=False, startrow=2)
        ws = writer.sheets["Учебный план"]
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(output.columns))
        title = ws.cell(1, 1, "МОЙ УЧЕБНЫЙ ПЛАН")
        title.font = Font(size=17, bold=True, color="FFFFFF")
        title.fill = PatternFill("solid", fgColor="162440")
        title.alignment = Alignment(horizontal="center")
        ws.row_dimensions[1].height = 34
        for cell in ws[3]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="274D79")
            cell.alignment = Alignment(horizontal="center")
        # Every date forms a visually distinct block, including multiple
        # subjects and reviews on the same day.
        last_day = None
        group_start = 4
        groups = []
        day_index = -1
        for row in ws.iter_rows(min_row=4):
            current_day = row[0].value.date() if hasattr(row[0].value, "date") else row[0].value
            if current_day != last_day:
                if last_day is not None:
                    groups.append((group_start, row[0].row - 1))
                group_start = row[0].row
                day_index += 1
                last_day = current_day
            status = row[2].value
            bg = ("F7DDE0" if status == "⛔ Недоступен" else
                  "DDF4E4" if status == "🌿 Отдых" else
                  "FFF0C8" if status == "🔁 Повторение" else
                  ("EAF1FA" if day_index % 2 == 0 else "FFFFFF"))
            for cell in row:
                cell.fill = PatternFill("solid", fgColor=bg)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
                if row[0].row == group_start:
                    cell.border = Border(top=Side(style="medium", color="42658D"))
            row[0].number_format = "DD.MM.YYYY"
            ws.row_dimensions[row[0].row].height = 28
        if last_day is not None:
            groups.append((group_start, ws.max_row))
        for first, last in groups:
            if last > first:
                ws.merge_cells(start_row=first, start_column=1, end_row=last, end_column=1)
                ws.merge_cells(start_row=first, start_column=2, end_row=last, end_column=2)
            for col in (1, 2):
                cell = ws.cell(first, col)
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
                cell.font = Font(bold=True, color="193B62", size=11)
        for i, width in enumerate([16, 19, 19, 35, 24, 12, 18], 1):
            ws.column_dimensions[get_column_letter(i)].width = width
        ws.freeze_panes = "A4"
        ws.auto_filter.ref = f"A3:G{ws.max_row}"
    return buffer.getvalue()
