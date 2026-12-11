"""Context-aware Pixel planner tools. AI proposes actions; Python validates and applies."""
import json
import re
import ast
import operator
import time
from datetime import date, timedelta
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

MODEL = "gemini-2.5-flash-lite"
ALLOWED = {"chat", "overview", "tasks", "schedule", "priority", "export",
           "create_task", "edit_task", "delete_task", "complete_task",
           "set_availability", "settings", "set_preferences", "cancel", "confirm"}

def remember_facts(memory, message):
    """Keep explicitly supplied personal facts, locally per browser."""
    memory = dict(memory or {})
    text = str(message).strip()
    name = re.search(r"(?:меня зовут|мое имя|моё имя)\\s*[:—-]?\\s*([А-ЯЁа-яёA-Za-z]{2,35})", text, re.I)
    if name:
        memory["name"] = name.group(1).capitalize()
    if re.search(r"(?:забудь|не запоминай|удали из памяти)\\s+(?:мое|моё|мое имя|имя|все|всё)", text, re.I):
        memory.pop("name", None)
    return memory


def local_answer(question, memory):
    q = question.strip().lower().replace("ё", "е")
    if re.search(r"(?:как меня зовут|помнишь мое имя|скажи мое имя)", q):
        return ("Тебя зовут " + memory["name"] + ".") if memory.get("name") else "Ты пока не называл мне своё имя."
    if re.fullmatch(r"[\\d\\s+*/().,-]+", q) or re.search(r"^(?:сколько будет|посчитай|вычисли)\\s+[\\d\\s+*/().,-]+\\??$", q):
        expression = re.sub(r"^(?:сколько будет|посчитай|вычисли)\\s+", "", q).rstrip("?").replace(",", ".")
        try:
            tree = ast.parse(expression, mode="eval")
            ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                   ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}
            def calc(node):
                if isinstance(node, ast.Expression): return calc(node.body)
                if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
                if isinstance(node, ast.UnaryOp) and type(node.op) in ops: return ops[type(node.op)](calc(node.operand))
                if isinstance(node, ast.BinOp) and type(node.op) in ops: return ops[type(node.op)](calc(node.left), calc(node.right))
                raise ValueError("Недопустимое выражение")
            value = calc(tree)
            if abs(value) < 1e15:
                return str(int(value) if float(value).is_integer() else round(value, 10))
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            return None
    return None


def interpret_pixel(messages, api_key, context):
    if not api_key:
        raise RuntimeError("Gemini API Key не настроен.")
    instruction = (
        "Ты Пиксель, помощник AI Student Planner. У тебя есть данные сайта в CONTEXT и память пользователя в CONTEXT.memory. "
        "Отвечай по-русски дружелюбно и точно на ЛЮБЫЕ вопросы, включая математику, общение и учебу. Не своди разговор к планированию. Не придумывай задачи или результаты. "
        "Возвращай только JSON с полями intent, reply, task_id, fields, date, minutes. "
        "intent один из: chat, overview, tasks, schedule, priority, export, create_task, "
        "edit_task, delete_task, complete_task, set_availability, settings, cancel, confirm. "
        "overview = обзор сайта/прогресса, tasks = список заданий, schedule = показать учебный план, "
        "priority = объяснить приоритеты, export = скачать Excel, settings = показать настройки. "
        "create_task = добавить задание, edit_task = изменить существующее, delete_task = удалить, "
        "complete_task = отметить выполненным или невыполненным. "
        "set_availability = изменить доступные минуты в дату или день недели (0 = выходной). "
        "set_preferences = изменить общий лимит часов в день или предпочтение отдыха в выходные. "
        "Для set_preferences fields может содержать hours_per_day (1..12), prefer_weekends (boolean). "
        "Для set_availability fields.weekday = 0..6 если пользователь говорит про день недели. "
        "При создании/редактировании fields может содержать только name, subject, "
        "start_date, deadline, difficulty, hours, done. Даты YYYY-MM-DD. "
        "task_id должен быть ТОЧНО id из CONTEXT, если задание однозначно найдено; иначе пусто. "
        "date = ISO дата YYYY-MM-DD, minutes = число 0..1440. "
        "Не заполняй пропущенные обязательные поля выдуманными данными. "
        "Если пользователь просит сделать действие, выбери соответствующий intent, даже если "
        "не все параметры известны: приложение уточнит их в форме. "
        "Для обычной беседы intent=chat. При словах 'покажи расписание', 'распиши мой день', "
        "'что по расписанию' intent=schedule. При 'добавь задание' intent=create_task. "
        "При 'создай расписание' intent=schedule, поскольку план строится автоматически. "
        "При просьбе изменить график в день date/минуты используй set_availability. "
        "Не заявляй, что что-то изменено, пока приложение не подтвердит. "
        "Не предлагай изменять код, дизайн, секреты или права доступа. "
        "СЕГОДНЯ: " + str(date.today()) + "\nCONTEXT:\n" +
        json.dumps(context, ensure_ascii=False, default=str)[:22000]
    )
    history = [{"role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content", ""))[:2200]}]}
               for m in messages[-30:] if m.get("role") in ("assistant", "user")]
    payload = {"systemInstruction": {"parts": [{"text": instruction}]},
               "contents": history,
               "generationConfig": {"temperature": 0.15, "maxOutputTokens": 1300,
                                    "responseMimeType": "application/json"}}
    req = Request("https://generativelanguage.googleapis.com/v1beta/models/" +
                  MODEL + ":generateContent",
                  data=json.dumps(payload).encode("utf-8"),
                  headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                  method="POST")
    try:
        result = None
        for attempt in range(3):
            try:
                with urlopen(req, timeout=25) as response:
                    result = json.load(response)
                break
            except HTTPError as exc:
                if exc.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if exc.code in (429, 500, 502, 503, 504):
                    raise RuntimeError("Gemini временно перегружен. Попробуй через минуту.") from None
                raise RuntimeError("Gemini HTTP " + str(exc.code) + ". Проверь API Key и доступ к модели.") from None
            except (URLError, TimeoutError):
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError("Gemini временно недоступен.") from None
    raw = "".join(part.get("text", "") for part in
                  result.get("candidates", [{}])[0].get("content", {}).get("parts", []))
    try:
        action = json.loads(raw)
    except (ValueError, TypeError):
        raise RuntimeError("Gemini вернул некорректный ответ.") from None
    if not isinstance(action, dict):
        raise RuntimeError("Некорректный формат Gemini.")
    intent = action.get("intent")
    if intent not in ALLOWED:
        intent = "chat"
    fields = action.get("fields")
    return {"intent": intent,
            "reply": str(action.get("reply") or "")[:1800],
            "task_id": str(action.get("task_id") or "")[:100],
            "fields": fields if isinstance(fields, dict) else {},
            "date": str(action.get("date") or "")[:12],
            "minutes": action.get("minutes")}

def validate_task_fields(fields, existing=None):
    allowed = {"name", "subject", "start_date", "deadline", "difficulty", "hours", "done"}
    data = dict(existing or {})
    for key, value in fields.items():
        if key in allowed and value is not None:
            data[key] = value
    for key in ("name", "subject"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError("Укажи название и предмет.")
        data[key] = data[key].strip()[:160]
    for key in ("start_date", "deadline"):
        data[key] = date.fromisoformat(str(data[key])).isoformat()
    if data["start_date"] > data["deadline"]:
        raise ValueError("Начало не может быть позже дедлайна.")
    data["difficulty"] = int(data["difficulty"])
    data["hours"] = float(data["hours"])
    if not 1 <= data["difficulty"] <= 5 or not .5 <= data["hours"] <= 100:
        raise ValueError("Сложность 1–5, часы 0.5–100.")
    data["done"] = bool(data.get("done", False))
    return data
