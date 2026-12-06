"""Optional Gemini conversation for Arunaz. No API key is stored in source control."""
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
            "Ты Аруназ, дружелюбный текстовый учебный помощник приложения AI Student Planner 2.0. "
            "Отвечай на русском кратко и по делу. Помогай объяснять учебные темы и планировать занятия. "
            "Ты не можешь самостоятельно менять расписание. Изменения выполняет приложение только "
            "после предварительного просмотра и явного подтверждения пользователя. "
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
