"""Optional Gemini conversation for Pixel. No API key is stored in source control."""
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

MODEL = "gemini-3.5-flash-lite"

def ask_gemini(messages, api_key):
    """Return a helpful Russian reply, or raise a human-readable error."""
    if not api_key:
        raise ValueError("Ключ Gemini не настроен в Streamlit Secrets.")
    history = [
        {"role": "model" if item.get("role") == "assistant" else "user",
         "parts": [{"text": str(item.get("content", ""))[:4000]}]}
        for item in messages[-12:] if item.get("role") in ("assistant", "user")
    ]
    payload = {
        "systemInstruction": {"parts": [{"text":
            "Ты Пиксель, дружелюбный текстовый учебный помощник приложения AI Student Planner 2.0. "
            "Отвечай на русском кратко и по делу. Помогай объяснять учебные темы и планировать занятия. "
            "Можешь свободно общаться на любые темы, шутить и поддерживать. Не своди каждую беседу к учёбе. "
            "Если человек рассказывает о горе, утрате или душевных переживаниях, сначала внимательно отреагируй на чувства, "
            "не предлагай расписание без прямой просьбы. Не ставь диагнозы. "
            "Расписание меняет только приложение, а не текстовый ответ. "
            "Не утверждай, что расписание изменено, если приложение этого не подтвердило."}]},
        "contents": history,
        "generationConfig": {"temperature": 0.5, "maxOutputTokens": 700},
    }
    url = "https://generativelanguage.googleapis.com/v1beta/models/" + MODEL + ":generateContent"
    request = Request(url, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                      method="POST")
    try:
        with urlopen(request, timeout=18) as response:
            data = json.load(response)
    except HTTPError as exc:
        # Show the provider's diagnostic message, never request headers or credentials.
        detail = ""
        try:
            error_data = json.loads(exc.read().decode("utf-8", errors="replace"))
            detail = str(error_data.get("error", {}).get("message", ""))
        except (ValueError, AttributeError, OSError):
            detail = ""
        # Keep diagnostics short and avoid exposing a credential echoed by a provider.
        if api_key:
            detail = detail.replace(api_key, "[скрыто]")
        detail = detail[:500].replace("\\n", " ")
        raise RuntimeError(
            "Gemini HTTP " + str(exc.code) +
            (": " + detail if detail else ". Проверь доступ к модели и настройки API.")
        ) from None
    except (URLError, TimeoutError) as exc:
        raise RuntimeError("Не удалось связаться с Gemini. Попробуй позже.") from exc
    parts = data.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    answer = "".join(part.get("text", "") for part in parts).strip()
    if not answer:
        raise RuntimeError("Gemini не вернул текстовый ответ.")
    return answer


def understand_arunaz(messages, api_key, today):
    """Gemini interprets the conversation into a typed action, never executes it."""
    if not api_key:
        raise ValueError("Gemini API key отсутствует.")
    history = [{"role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content", ""))[:2500]}]}
               for m in messages[-16:] if m.get("role") in ("user", "assistant")]
    instruction = (
        "Ты Пиксель, живой, тёплый русскоязычный собеседник. Общайся свободно, естественно, "
        "не своди разговор к расписанию, не повторяй шаблоны. Сегодня " + str(today) + ". "
        "Возвращай только JSON: {reply:string, intent:string, dates:array, weekdays:array, "
        "minutes:number|null, confirm:boolean}. "
        "intent может быть chat, schedule, cancel, confirm. "
        "schedule ТОЛЬКО если человек действительно просит изменить нагрузку или обсуждает конкретное "
        "изменение. При горе, депрессии, проблемах в семье, обычных разговорах intent=chat, "
        "не предлагай менять расписание, если не просили. Поддерживай бережно, не диагностируй. "
        "Если есть непосредственный риск самоповреждения, советуй срочно обратиться к экстренной помощи "
        "и человеку рядом. "
        "dates: ISO даты YYYY-MM-DD, для которых пользователь явно просит ИЗМЕНИТЬ нагрузку; "
        "например 20 и 21 декабря — ровно две даты. Дата дедлайна, упомянутая как срок "
        "(например до 30 декабря), НЕ является датой ограничения и НИКОГДА не включается в dates. "
        "Не переносить даты ограничений из старых сообщений, если пользователь указал новые. "
        "weekdays: числа 0..6 для повторяющихся дней недели. "
        "minutes: желаемый максимум минут в день, если он указан; ноль значит отдых. "
        "Если сказано 'мало учиться' без точного времени, предложи 30–45 минут и спроси сколько выбрать; "
        "не выдавай предложение за выполненное действие. "
        "Если 1–5 минут, мягко предложи отдых или 10 минут и спроси выбор, "
        "но уважай явное решение пользователя. 10, 11, 12, 15, 30, 45 и любые другие "
        "минуты допустимы без округления. "
        "Если дата или длительность известна из предыдущих реплик, используй контекст. "
        "При просьбе изменить расписание не обещай кнопки, которых нет. "
        "Приложение само покажет краткую сводку и кнопку подтверждения, "
        "поэтому не спрашивай разрешения на предварительный просмотр. "
        "confirm=true только при явном подтверждении уже предложенного изменения. "
        "Не утверждай, что изменения уже сохранены. "
        "reply: естественный ответ пользователю, без выдуманных выполненных действий."
    )
    payload = {
        "systemInstruction": {"parts": [{"text": instruction}]},
        "contents": history,
        "generationConfig": {"temperature": 0.65, "maxOutputTokens": 1100,
                             "responseMimeType": "application/json"}
    }
    url = "https://generativelanguage.googleapis.com/v1beta/models/" + MODEL + ":generateContent"
    request = Request(url, data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                      method="POST")
    try:
        with urlopen(request, timeout=25) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise RuntimeError("Gemini HTTP " + str(exc.code) + ". Проверь доступ к модели.") from None
    except (URLError, TimeoutError):
        raise RuntimeError("Нет связи с Gemini.") from None
    raw = "".join(p.get("text", "") for p in
                  result.get("candidates", [{}])[0].get("content", {}).get("parts", []))
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        raise RuntimeError("Gemini вернул некорректный формат ответа.") from None
    if not isinstance(data, dict):
        raise RuntimeError("Некорректный ответ Gemini.")
    return data
