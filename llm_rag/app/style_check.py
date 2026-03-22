import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.runnables import RunnableLambda

from llm import llm


def check_style(text: str) -> str:
    """Проверяет наличие слова 'ты' в ответе"""
    if re.search(r'\bты\b|\bтебя\b|\bтвой\b|\bтвоя\b|\bтвоё\b', text, re.IGNORECASE):
        print(f"⚠️ НАРУШЕНИЕ СТИЛЯ: обнаружено обращение на 'ты' в ответе: {text[:100]}...")
    return text


def naive_style_check():
    # Тест 1: правильный стиль
    print("Тест 1: правильный стиль")
    prompt = ChatPromptTemplate.from_messages([
        ("system", "Ты помощник компании. Обращайся к клиенту на 'Вы'. Отвечай кратко, не более 100 символов."),
        ("human", "{question}")
    ])

    chain = prompt | llm | StrOutputParser() | RunnableLambda(check_style)  # ← Проверка стиля
    result = chain.invoke({"question": "Здравствуйте, я не могу разобраться с оплатой, куда нажимать?"})
    print(f"Ответ: {result}\n")

    # Тест 2: неправильный стиль (специально провоцируем)
    print("\nТест 2: провоцируем нарушение")
    bad_prompt = ChatPromptTemplate.from_messages([
        ("system", "Общайся неформально, на 'ты'. Отвечай кратко, не более 100 символов."),
        ("human", "{question}")
    ])

    bad_chain = bad_prompt | llm | StrOutputParser() | RunnableLambda(check_style)
    result = bad_chain.invoke({"question": "Здравствуйте, я не могу разобраться с оплатой, куда нажимать?"})
    print(f"Ответ: {result}")


def llm_style_check():
    system_message = "Ты – помощник, оценивающий стиль ответа по заданным правилам. \
        Критерии: (1) тон ответа – деловой, вежливый; (2) речь от третьего лица, \
        избегать местоимения 'я'; (3) нет жаргона, только профессиональные термины. \
        Ответь в формате JSON с полями: formality_score (0-10), no_first_person (True/False), comment."

    user_message = "Оцени стиль следующего ответа:\n\"\"\"\n{answer_text}\n\"\"\""

    prompt = ChatPromptTemplate.from_messages([
        SystemMessagePromptTemplate.from_template(system_message),
        HumanMessagePromptTemplate.from_template(user_message)
    ])

    chain = prompt | llm

    response = chain.invoke({"answer_text": 'Проделана работа по улучшению бизнес метрик, клиенты остались довольны'})
    print(response.content)

    # Вывод:
    '''
    {
      "formality_score": 7,
      "no_first_person": true,
      "comment": "Ответ выдержан в деловом стиле, без использования местоимения «я» и жаргона. 
          Тон достаточно формальный, однако фраза может быть чуть более развернутой для усиления 
          профессионального звучания."
    }
    '''