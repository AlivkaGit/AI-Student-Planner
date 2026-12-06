"""Small, deterministic Russian-language preference interpreter for the planner."""
import re
from datetime import date, timedelta

DAYS = {"понедельник": 0, "вторник": 1, "среду": 2, "среда": 2,
        "четверг": 3, "пятницу": 4, "пятница": 4, "субботу": 5, "суббота": 5,
        "воскресенье": 6}
STEMS = {0: "понедельник", 1: "вторник", 2: "сред", 3: "четверг",
         4: "пятниц", 5: "суббот", 6: "воскресень"}
NUMBERS = {"ноль": 0, "один": 1, "одного": 1, "одну": 1, "два": 2, "двух": 2,
           "две": 2, "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
           "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "двенадцать": 12}

def interpret(message):
    s = message.lower().replace("ё", "е")
    changes = {}
    for weekday, stem in STEMS.items():
        if not re.search(stem + r"\w*", s):
            continue
        # Match within a short clause around the weekday, not a different day.
        clauses = re.split(r"[,;.!?]|\s+а\s+|\s+но\s+", s)
        for clause in clauses:
            if not re.search(stem + r"\w*", clause):
                continue
            negative = bool(re.search(r"не хочу|не могу|не буду|без учеб|без занят|выходн|отдых|освобод|убер|исключ|недоступ", clause))
            hour = re.search(r"(?:максимум|не больше|не более|только|лишь|могу|готов|по)\s+(\d+(?:[.,]\d+)?|" + "|".join(NUMBERS) + r")\s*(?:час|ч\b)", clause)
            if hour:
                raw = hour.group(1)
                changes[weekday] = float(raw.replace(",", ".")) if raw[0].isdigit() else float(NUMBERS[raw])
            elif negative:
                changes[weekday] = 0.0
    return changes

def explain_changes(changes):
    labels = ["понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье"]
    return "; ".join(f"{labels[d]}: {'без занятий' if h == 0 else f'{h:g} ч максимум'}" for d, h in sorted(changes.items()))


MONTHS = {"январ": 1, "феврал": 2, "март": 3, "апрел": 4, "ма": 5,
          "июн": 6, "июл": 7, "август": 8, "сентябр": 9, "октябр": 10,
          "ноябр": 11, "декабр": 12}

def parse_calendar_dates(message, today=None):
    """Extract explicit dates such as '15 и 16 декабря' or '15.12.2026'."""
    today = today or date.today()
    s = message.lower().replace("ё", "е")
    result = set()
    for m in re.finditer(r"(?<!\d)(\d{1,2})[./-](\d{1,2})(?:[./-](\d{4}))?(?!\d)", s):
        try:
            year = int(m.group(3)) if m.group(3) else today.year
            d = date(year, int(m.group(2)), int(m.group(1)))
            if not m.group(3) and d < today:
                d = date(year + 1, d.month, d.day)
            result.add(d.isoformat())
        except ValueError:
            continue
    for stem, month in MONTHS.items():
        pattern = r"(?<!\d)(\d{1,2})(?:\s*(?:,|и|-)\s*(\d{1,2}))?\s+" + stem + r"\w*(?:\s+(\d{4}))?"
        for m in re.finditer(pattern, s):
            year = int(m.group(3)) if m.group(3) else today.year
            for day in (m.group(1), m.group(2)):
                if not day:
                    continue
                try:
                    d = date(year, month, int(day))
                    if not m.group(3) and d < today:
                        d = date(year + 1, month, int(day))
                    result.add(d.isoformat())
                except ValueError:
                    pass
    return sorted(result)

def parse_hours(message):
    """Return explicit daily-hour limit, including 'вообще не учиться'."""
    s = message.lower().replace("ё", "е")
    if re.search(r"вообще не (?:хочу )?уч|полностью отдых|совсем не уч|ноль час|без учебы", s):
        return 0.0
    pattern = r"(?<!\d)(\d+(?:[.,]\d+)?|" + "|".join(NUMBERS) + r")\s*(?:час(?:а|ов)?|ч\b)"
    m = re.search(pattern, s)
    if not m:
        return None
    raw = m.group(1)
    val = float(raw.replace(",", ".")) if raw[0].isdigit() else float(NUMBERS[raw])
    return val if 0 <= val <= 12 else None
