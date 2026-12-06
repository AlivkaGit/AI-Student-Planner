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
        if not re.search(stem + r"\\w*", s):
            continue
        # Match within a short clause around the weekday, not a different day.
        clauses = re.split(r"[,;.!?]|\\s+а\\s+|\\s+но\\s+", s)
        for clause in clauses:
            if not re.search(stem + r"\\w*", clause):
                continue
            negative = bool(re.search(r"не хочу|не могу|не буду|без учеб|без занят|выходн|отдых|освобод|убер|исключ|недоступ", clause))
            hour = re.search(r"(?:максимум|не больше|не более|только|лишь|могу|готов|по)\\s+(\\d+(?:[.,]\\d+)?|" + "|".join(NUMBERS) + r")\\s*(?:час|ч\\b)", clause)
            if hour:
                raw = hour.group(1)
                changes[weekday] = float(raw.replace(",", ".")) if raw[0].isdigit() else float(NUMBERS[raw])
            elif negative:
                changes[weekday] = 0.0
    return changes

def explain_changes(changes):
    labels = ["понедельник", "вторник", "среду", "четверг", "пятницу", "субботу", "воскресенье"]
    return "; ".join(f"{labels[d]}: {'без занятий' if h == 0 else str(h).rstrip('0').rstrip('.') + ' ч максимум'}" for d, h in sorted(changes.items()))
