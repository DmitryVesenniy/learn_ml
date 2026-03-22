import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# Клиент читает ключ и базовый URL из окружения
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1"),
    # при желании можно задать request_timeout=15 для всех вызовов
)

resp = client.responses.create(
    model=os.getenv("OPENAI_API_MODEL", "gpt-4o"),  # название модели
    instructions="Ты дружелюбный ассистент. Отвечай кратко и по делу.", # Краткая инструкция ассистенту (необязательно)
    input="Привет! Расскажи, что ты умеешь.", # Сам запрос (строка или массив «контента»)
    # Примеры полезных параметров:
    # temperature=0.7,
    # max_output_tokens=300,
    # timeout=15,  # чтобы не вешать приложение при долгом ответе
)

# 1) Выводим ответ(самый простой способ)
print(resp.output_text)

# 2) При необходимости — посмотреть «сырой» объект целиком
# (структура может меняться от версии к версии, это нормально)
print(resp)
