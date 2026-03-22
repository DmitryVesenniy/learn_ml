# 3.5 Архитектуры RAG в langchain
import os
from typing import Final

from dotenv import load_dotenv
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.tools import create_retriever_tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError

load_dotenv()
MODEL: Final[str] = os.getenv("OPENAI_API_MODEL", "gpt-5")
model = ChatOpenAI(model=MODEL, temperature=0)

max_iterations = 5
recursion_limit = 2 * max_iterations + 1
"""
Почему формула 2 * max_iterations + 1?

Каждая итерация агента = 2 шага:

Агент думает и вызывает инструмент
Инструмент выполняется и возвращает результат
Плюс 1 для финального ответа.

Пример: если хотим 5 итераций → recursion_limit = 2 * 5 + 1 = 11 
"""


@tool
def vasya_bio() -> str:
    """Биография васи"""
    return 'Вася живёт в Москве и работает в пиццерии. Васе 23 года и он мечтает стать Рок звездой'


def example_1():
    agent = create_agent(
        model="gpt-5",
        system_prompt='Если тебя спросят про Васю, используй инструмент vasya_bio чтобы найти ответ про Васю',
        tools=[vasya_bio]
    )

    result = agent.invoke({"messages": ["Придумай историю про Васю, основываясь на его биографии"]})
    print(result)


def example_2():
    documents = [Document(page_content="Фирма ООО 'Одуванчик' основана в 2015 году"),
                 Document(page_content="Директор ООО 'Одуванчик' Смирнов Иван Петрович"),
                 Document(page_content="Адрес ООО 'Одуванчик' ул.Ленина д.5")]

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(documents, embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # Превращаем наш retriever в инструмент:
    search_tool = create_retriever_tool(
        retriever=retriever,
        name="search_knowledge_base",
        description="Ищет информацию в базе фирме ООО 'Одуванчик'"
    )

    agent = create_agent(
        model=model,
        system_prompt="Ты полезный ассистент. Когда тебя спрашивают про ООО 'Одуванчик' "
                      "используй инструмент search_knowledge_base для поиска информации.",
        tools=[search_tool]
    )

    # Способ 1: Устанавливаем лимит при вызове
    max_iterations = 5
    recursion_limit = 2 * max_iterations + 1

    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": "Какая погода?"}]},
            {"recursion_limit": recursion_limit}  # Передаём лимит
        )
        print(result["messages"][-1].content)
    except GraphRecursionError:
        print("Агент остановлен: превышен лимит итераций")

    # Способ 2: Создаём агента с лимитом через .with_config()
    agent_with_limit = agent.with_config(recursion_limit=11)

    try:
        result = agent_with_limit.invoke(
            {"messages": [{
                "role": "user",
                "content": "Найди информацию о Python"
            }]
            })
        print(result["messages"][-1].content)
    except GraphRecursionError:
        print("Агент остановлен: превышен лимит итераций")


if __name__ == '__main__':
    example_1()
    example_2()
