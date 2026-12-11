"""Context-aware Pixel planner tools. AI proposes actions; Python validates and applies."""
import json
import re
import ast
import operator
import time
from datetime import date, timedelta
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

MODEL = "gemini-2.5-flash"
ALLOWED = {"chat", "overview", "tasks", "schedule", "priority", "export",
           "create_task", "edit_task", "delete_task", "complete_task",
           "set_availability", "settings", "set_preferences", "cancel", "confirm"}

def remember_facts(memory, message):
    """Store user-provided name locally, independently for each browser."""
    memory = dict(memory or {})
    message = str(message).strip()
    if re.search(r"(?:забудь|удали из памяти|не запоминай)\s+(?:мо[её]\s+)?имя", message, re.I):
        memory.pop("name", None)
        return memory
    patterns = (
        r"\bменя\s+зовут\s+([А-ЯЁа-яёA-Za-z]{2,35})\b",
        r"\bменя\s+([А-ЯЁа-яёA-Za-z]{2,35})\s+зовут\b",
        r"\bмо[её]\s+имя\s*[:—-]?\s*([А-ЯЁа-яёA-Za-z]{2,35})\b",
        r"^\s*я\s+([А-ЯЁа-яёA-Za-z]{2,35})\s*$",
    )
    for pattern in patterns:
        match = re.search(pattern, message, re.I)
        if match:
            memory["name"] = match.group(1).capitalize()
            break
    return memory


def local_answer(question, memory):
    q = question.strip().lower().replace("ё", "е")
    if re.search(r"(?:как меня зовут|помнишь мое имя|скажи мое имя|знаешь мое имя)", q):
        return ("Тебя зовут " + memory["name"] + ".") if memory.get("name") else "Ты пока не называл мне своё имя."
    # Recognize arithmetic in natural speech without relying on a particular example.
    normalized = q.replace("×", "*").replace("÷", "/").replace("х", "*")
    normalized = re.sub(r"^(?:сколько\s+будет|посчитай|вычисли|реши|сколько)\s*", "", normalized)
    normalized = re.sub(r"\s*(?:скок|сколько|будет|равно|ответ|получится|получим|а)\s*\??\s*$", "", normalized)
    expression = normalized.strip().rstrip("?").strip().replace(",", ".")
    if not expression or len(expression) > 160 or not re.fullmatch(r"[\d\s+*/().-]+", expression):
        return None
    try:
        tree = ast.parse(expression, mode="eval")
        ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.USub: operator.neg, ast.UAdd: operator.pos}
        def calc(node, depth=0):
            if depth > 25:
                raise ValueError("Слишком сложное выражение")
            if isinstance(node, ast.Expression):
                return calc(node.body, depth + 1)
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                if abs(node.value) > 1e15:
                    raise ValueError("Слишком большое число")
                return node.value
            if isinstance(node, ast.UnaryOp) and type(node.op) in ops:
                return ops[type(node.op)](calc(node.operand, depth + 1))
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                return ops[type(node.op)](calc(node.left, depth + 1), calc(node.right, depth + 1))
            raise ValueError("Недопустимое выражение")
        value = calc(tree)
        if abs(value) <= 1e15:
            return str(int(value) if float(value).is_integer() else round(value, 10))
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError, TypeError):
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
    # Keep only conversation from the first user turn; older assistant-only
    # introductions are not valid conversation starts on every Gemini model.
    while history and history[0]["role"] != "user":
        history.pop(0)
    if not history:
        history = [{"role": "user", "parts": [{"text": "Привет"}]}]
    payload = {"systemInstruction": {"parts": [{"text": instruction}]},
               "contents": history,
               "generationConfig": {"temperature": 0.15, "maxOutputTokens": 1300,
                                    "responseMimeType": "application/json"}}
    def request_model(model):
        req = Request("https://generativelanguage.googleapis.com/v1beta/models/" +
                      model + ":generateContent",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                      method="POST")
        with urlopen(req, timeout=25) as response:
            return json.load(response)

    def available_models():
        req = Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=100",
                      headers={"x-goog-api-key": api_key})
        with urlopen(req, timeout=15) as response:
            models = json.load(response).get("models", [])
        return [m["name"].split("/")[-1] for m in models
                if "generateContent" in m.get("supportedGenerationMethods", [])]

    result = None
    candidates = [MODEL, "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    tried_single_turn = set()
    last_error = None
    for model in candidates:
        for attempt in range(2):
            try:
                result = request_model(model)
                break
            except HTTPError as exc:
                last_error = exc.code
                try:
                    detail = json.loads(exc.read().decode("utf-8", errors="replace"))
                    google_error = detail.get("error", {}).get("message", "")
                except (ValueError, UnicodeError):
                    google_error = ""
                if exc.code == 400:
                    # Some preview models reject multi-turn chat; retry once
                    # with only the current user message while preserving
                    # system context and the app's full current state.
                    if "Multiturn chat is not enabled" in google_error and model not in tried_single_turn:
                        tried_single_turn.add(model)
                        payload["contents"] = [history[-1]] if history[-1]["role"] == "user" else [
                            {"role": "user", "parts": [{"text": str(messages[-1].get("content", ""))}]}]
                        try:
                            result = request_model(model)
                            break
                        except HTTPError as retry_exc:
                            raise RuntimeError("Gemini HTTP " + str(retry_exc.code) + " при повторном запросе.") from None
                    raise RuntimeError("Gemini отклонил запрос (400): " +
                                       (google_error[:320] or "неверный формат запроса")) from None
                if exc.code == 404:
                    if not any(m.startswith("gemini-") and m not in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash") for m in candidates):
                        try:
                            names = available_models()
                            alternatives = [m for m in names if "flash" in m.lower() and m != MODEL and not any(tag in m.lower() for tag in ("tts", "audio", "image", "live", "embedding", "thinking", "computer"))]
                            candidates.extend(alternatives[:4])
                        except (HTTPError, URLError, TimeoutError, ValueError):
                            pass
                    break
                if exc.code in (429, 500, 502, 503, 504) and attempt < 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if exc.code in (429, 500, 502, 503, 504):
                    break
                raise RuntimeError("Gemini HTTP " + str(exc.code) + ". Проверь API Key и доступ к модели.") from None
            except (URLError, TimeoutError):
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise RuntimeError("Gemini временно недоступен.") from None
        if result is not None:
            break
    if result is None:
        raise RuntimeError("Gemini HTTP " + str(last_error or "ошибка") +
                           ". Ни одна доступная модель не ответила.") from None
    raw = "".join(part.get("text", "") for part in
                  result.get("candidates", [{}])[0].get("content", {}).get("parts", []))
    try:
        action = json.loads(raw)
    except (ValueError, TypeError):
        # Some models return prose or fenced JSON even when JSON was requested.
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\\s*|\\s*```$", "", cleaned, flags=re.I).strip()
        try:
            action = json.loads(cleaned)
        except (ValueError, TypeError):
            if cleaned:
                action = {"intent": "chat", "reply": cleaned[:1800]}
            else:
                raise RuntimeError("Gemini не вернул текст ответа. Попробуй ещё раз.") from None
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
