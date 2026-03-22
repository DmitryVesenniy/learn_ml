from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate, MessagesPlaceholder, SystemMessagePromptTemplate, \
    HumanMessagePromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, RunnableBranch, RunnableWithMessageHistory

from llm import llm
from app.storages.storage import MemoryWithSystemPrepend


# ChatPromptTemplate
def chat_prompt_template():
    prompt = ChatPromptTemplate.from_template("Привет. Меня зовут {name}")
    res = prompt.invoke("Дима")

    print(f"to_string: \"{res.to_string()}\"")
    print(f"to_message: \"{res.to_messages()}\"")
    print(f"to_json: \"{res.to_json()}\"")


# Runnables
"""
Runnables — это универсальные объекты, которые можно запускать. 
Они представляют собой отдельные вычислительные шаги или блоки, 
которые принимают входные данные и возвращают результат. 
По сути, это замена старой концепции цепочек (Chains) и отдельных LLM шагов, но с 
более модульной и гибкой архитектурой.
"""
def runnable_prompt_template():
    chain = RunnablePassthrough()
    res = chain.invoke("Привет!")  # "Привет!" → llm

    print(f"res: \"{res}\"")
    print(f"type res: \"{type(res)}\"")

    prompt = ChatPromptTemplate.from_template("Привет. Меня зовут {name}")
    chain = {"name": RunnablePassthrough()} | prompt

    res = chain.invoke("Ваня")

    print(f"to_string: \"{res.to_string()}\"")
    print(f"to_message: \"{res.to_messages()}\"")
    print(f"to_json: \"{res.to_json()}\"")

    chain = (
            {"name": RunnablePassthrough()}
            | RunnablePassthrough.assign(second_name=lambda x: "Иванов")
    )

    res = chain.invoke("Вася")
    print(f"res: \"{res}\"")


# RunnableLambda
"""
RunnableLambda — применяет функцию
Польза этого объекта очевидна, можно написать костюмную функцию обработки или 
короткий скрипт с помощью lambda прямо в аргументе
"""
def runnable_lambda_template():
    def uppercase(text):
        return text.upper()

    chain = RunnableLambda(uppercase)
    res = chain.invoke("hello")

    print(f"res: \"{res}\"")
    print(f"type res: \"{type(res)}\"")


# RunnableBranch
# Условная логика — RunnableBranch
def runnable_branch_template():
    def is_question(x):
        return "?" in x["text"]

    prompt_for_questions = ChatPromptTemplate.from_template("вопрос: {text}")
    prompt_for_statements = ChatPromptTemplate.from_template("не вопрос: {text}")

    branch = RunnableBranch(
        (is_question, prompt_for_questions),  # Если вопрос
        prompt_for_statements,  # Иначе (default)
    )

    chain = {"text": RunnablePassthrough()} | branch
    result = chain.invoke("Какая сегодня погода?")
    print(result)


# PromptTemplate
def prompt_template():
    prompt = PromptTemplate(
        template=(
            "Ответь на вопрос в требуемом формате.\n"
            "{format_instructions}\n"
            "Вопрос: {user_question}\nОтвет:"
        ),
        input_variables=["user_question"],
        partial_variables={"format_instructions": "json"},
    )

    res = prompt.invoke("Как жить эту жизть")

    print(f"to_string: \"{res.to_string()}\"")
    print(f"to_message: \"{res.to_messages()}\"")
    print(f"to_json: \"{res.to_json()}\"")


def prompt_chain_template():
    def get_session_history(session_id: int) -> InMemoryChatMessageHistory:
        return InMemoryChatMessageHistory(
            messages=[
                SystemMessage("первый вопрос"),
                HumanMessage("второй вопрос"),
            ])

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Ты полезный ассистент."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}"),
    ])


    res = prompt.invoke({"history": ["первый вопрос", "второй вопрос"], "question": "Как жить эту жизть"})
    print(f"to_string: \"{res.to_string()}\"")
    print(f"to_message: \"{res.to_messages()}\"")
    print(f"to_json: \"{res.to_json()}\"")

    chain_with_history = RunnableWithMessageHistory(
        prompt,  # Цепочка с историей
        get_session_history,  # метод для получения истории
        input_messages_key="question",  # ключ для вопроса
        history_messages_key="history",  # ключ для истории
    )
    res = chain_with_history.invoke(
        {"question": "Как жить эту жизть"},
        {"configurable": {"session_id": 1111}}
    )
    print(f"to_string: \"{res.to_string()}\"")
    print(f"to_message: \"{res.to_messages()}\"")
    print(f"to_json: \"{res.to_json()}\"")


def prompt_with_system_message_template():
    chat_template = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template("Ты — опытный переводчик."),
        HumanMessagePromptTemplate.from_template("Переведи текст с английского на русский:\n\"{input_text}\"")
    ])

    res = chat_template.invoke({"input_text": "Доброе утро"})
    print(f"to_string: \"{res.to_string()}\"")
    print(f"to_message: \"{res.to_messages()}\"")
    print(f"to_json: \"{res.to_json()}\"")


def prompt_system_message_template():
    support_memory = MemoryWithSystemPrepend(
        "Ты опытный ассистент поддержки интернет-провайдера. Ты всегда вежлив и доброжелателен. Отвечай не длиннее 100 символов.")
    client_memory = MemoryWithSystemPrepend(
        "Ты раздражённый клиент у которого не работает интернет. Стиль общения грубый. Отвечай не длиннее 100 символов.")

    def simple_chat(user_input: str, memory: MemoryWithSystemPrepend):
        memory.add_message(HumanMessage(content=user_input))
        response = llm.invoke(memory.messages)
        memory.add_message(response)

        return response.content

    response = "У меня за 3 года не было разрывов, а тут СРАЗУ ТРИ РАЗРЫВА!!!"
    print('[1] Клиент:', response)

    for i in range(12):
        response = simple_chat(response, support_memory)
        print(f"[{i + 1}] Поддержка: {response}\n")
        response = simple_chat(response, client_memory)
        print(f"[{i + 2}] Клиент: {response}")

    print("\n📊 Что видит модель (первые 6 сообщений в памяти поддержки):")
    for msg in support_memory.messages[:6]:
        print(f"  - {msg.__class__.__name__}: {msg.content[:50]}...")

    print(f"\n💾 Реально хранится: {len(support_memory._messages)} сообщений")
    print(f"📤 Отправляется в модель: {len(support_memory.messages)} сообщений (+ system)")


if __name__ == "__main__":
    print("########## chat_prompt_template: ")
    chat_prompt_template()

    print("########## runnable_prompt_template: ")
    runnable_prompt_template()

    print("########## runnable_lambda_template: ")
    runnable_lambda_template()

    print("########## runnable_branch_template: ")
    runnable_branch_template()

    print("########## prompt_template: ")
    prompt_template()

    print("########## prompt_chain_template: ")
    prompt_chain_template()

    print("########## prompt_with_system_message_template: ")
    prompt_with_system_message_template()

    print("########## prompt_system_message_template: ")
    prompt_system_message_template()