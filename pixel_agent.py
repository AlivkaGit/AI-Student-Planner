"""Context-aware Pixel planner tools. AI proposes actions; Python validates and applies."""
import json
from datetime import date, timedelta
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

MODEL = "gemini-3.5-flash-lite"
ALLOWED = {"chat", "overview", "tasks", "schedule", "priority", "export",
           "create_task", "edit_task", "delete_task", "complete_task",
           "set_availability", "settings", "set_preferences", "cancel", "confirm"}

def interpret_pixel(messages, api_key, context):
    if not api_key:
        raise RuntimeError("Gemini API Key не настроен.")
    instruction = (
        "Ты Пиксель, помощник AI Student Planner. У тебя есть данные сайта в CONTEXT. "
        "Отвечай по-русски дружелюбно и точно. Не придумывай задачи или результаты. "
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
        json.dumps(context, ensure_ascii=False, default=str)[:16000]
    )
    history = [{"role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content", ""))[:2200]}]}
               for m in messages[-12:] if m.get("role") in ("assistant", "user")]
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
        with urlopen(req, timeout=25) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError("Gemini HTTP " + str(exc.code) + ". Проверь API Key и модель.") from None
    except (URLError, TimeoutError):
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
