"""
Few-shot prompting основан на том, что в запрос (prompt) к модели включаются несколько примеров входных данных и
ожидаемых ответов. Таким образом, модель не обучается заранее на отдельном датасете, а получает «обучение на лету»
прямо внутри запроса. Эти примеры показывают ей формат, стиль и логику решения задачи.
"""
from langchain_community.vectorstores import Chroma
from langchain_core.example_selectors import SemanticSimilarityExampleSelector
from langchain_core.prompts import PromptTemplate, FewShotPromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings

from llm import llm


def few_shot_prompt():
    example_prompt = PromptTemplate.from_template(
        "Ввод: {input}\nВывод: {output}"
    )

    examples = [
        {"input": "happy", "output": "sad"},
        {"input": "tall", "output": "short"}
    ]

    prompt = FewShotPromptTemplate(
        examples=examples,
        example_prompt=example_prompt,
        prefix="Дайте антоним каждого слова:",
        suffix="Ввод: {input}\nВывод:",
        input_variables=["input"]
    )

    formatted_prompt = prompt.format(input="young")
    response = llm.invoke(formatted_prompt)

    print(response.content)  # Вывод: old


def few_shot_prompt_by_embedding():
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    example_prompt = PromptTemplate.from_template("Вопрос: {question}\nОтвет: {answer}")
    examples = [
        {"question": "Что делать, если опоздал на работу?",
         "answer": "Притворись, что это спецплан компании по тестированию терпения коллег."},
        {"question": "Как победить лень?",
         "answer": "Скажи лени, что завтра — её выходной, и действуй, пока она отдыхает."},
        {"question": "Что делать, если забыл день рождения друга?",
         "answer": "Сделай вид, что это сюрприз для него, и улыбайся, когда он удивлённо морщит лоб."}
    ]

    # Создание ExampleSelector (динамический выбор k ближайших примеров)
    example_selector = SemanticSimilarityExampleSelector.from_examples(
        examples=examples,
        embeddings=embeddings,
        vectorstore_cls=Chroma,
        k=2  # выбираем 2 ближайших примера
    )

    # Few-shot шаблон с динамическим ExampleSelector
    prompt = FewShotPromptTemplate(
        example_selector=example_selector,
        example_prompt=example_prompt,
        prefix="Отвечай на вопросы в шутливо-ироничном стиле, как в примерах:",
        suffix="Вопрос: {question}\nОтвет:",
        input_variables=["question"]
    )

    question = "Как объяснить начальнику, что проект задерживается?"

    formatted_prompt = prompt.format(question=question)
    print("formatted_prompt: ", formatted_prompt)

    # response = llm.invoke(formatted_prompt)
    # print(response.content)


if __name__ == "__main__":
    few_shot_prompt_by_embedding()