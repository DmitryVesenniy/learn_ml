import re

import pandas as pd

from langchain_core.runnables import RunnableLambda, RunnableParallel
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_text_splitters import TokenTextSplitter
import bs4


raw_text = """Статья 1.  Общее положение

Company Confidential 2024. Все права защищены.
Введение:   Данный документ...
...Содержание...
1.1. Определения.

Статья 2. Следующий раздел"""

def clean_text(text: str) -> str:
    # Удаляем упоминания "Company Confidential ..."
    text = re.sub(r"Company\s+Confidential\s+\d{4}\.\s+Все права защищены\.", " ", text)
    # Убираем 'Содержание...' как пример ненужного раздела
    text = re.sub(r"\.{3,}Содержание\.{3,}", " ", text)
    # Удаляем лишние переводы строк (больше 2 подряд превращаем в 1, одиночные в пробел)
    text = re.sub(r"\n{3,}", "\n\n", text)   # больше двух \n -> два \n
    text = re.sub(r"[ \t]+\n", "\n", text)   # убираем пробелы в конце строк
    text = re.sub(r"\n", " ", text)          # заменяем оставшиеся переводы строк пробелом
    # Убираем двойные пробелы
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def extract_table_as_dataframe(table_text: str) -> pd.DataFrame:
    """Преобразуем таблицу в DataFrame."""
    lines = table_text.strip().split('\n')
    rows = []
    for line in lines:
        if '|' in line:
            row = [cell.strip() for cell in line.split('|') if cell.strip()]
        else:
            row = [cell.strip() for cell in line.split('\t') if cell.strip()]
        if row:
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows[1:], columns=rows[0])
    return df

def table_as_string(df: pd.DataFrame) -> str:
    """Создаём описательный текст для каждой строки."""
    if df.empty:
        return ""
    descriptions = []
    for _, row in df.iterrows():
        desc = ". ".join([f"{col}: {row[col]}" for col in df.columns])
        descriptions.append(desc)
    return "\n".join(descriptions)


# 1. СОЗДАНИЕ RUNNABLE ЗАГРУЗЧИКОВ
class LoaderRunnable(RunnableLambda):
    def __init__(self, loader):
        super().__init__(lambda _: list(loader.lazy_load()))
        self.loader = loader


# 2. СОЗДАНИЕ RUNNABLE ОБРАБОТЧИКОВ (Функции обработки тут - это просто заглушки)
def clean_pdf_text(text: str) -> str:
    return text

def clean_html_text(text: str) -> str:
    return text

def normalize_text(text: str) -> str:
    return text.lower()

def apply_func_to_all_docs(func):
    def process_docs(docs):
        for doc in docs:
            doc.page_content = func(doc.page_content)
        return docs
    return process_docs


def main():
    cleaned = clean_text(raw_text)
    print(cleaned)
    # Вывод: Статья 1. Общее положение Введение: Данный документ 1.1. Определения. Статья 2. Следующий раздел

    table_example = """
    | Продукт | Цена | Количество | Статус |
    | Ноутбук | 50000 | 5 | В наличии |
    | Монитор | 15000 | 3 | Ограничено |
    | Клавиатура | 5000 | 10 | В наличии |
    """
    df = extract_table_as_dataframe(table_example)

    print("📊 Структурированные данные:")
    print(df.to_dict(orient='records'))
    print("\n📝 Описательный текст:")
    print(table_as_string(df))

    load_pdf = LoaderRunnable(PyMuPDFLoader("/Users/dmitrijvesennij/Downloads/Telegram Lite/tinyml-kniga-receptov.pdf"))
    load_html = LoaderRunnable(WebBaseLoader(
        web_paths=("https://docs.langchain.com/oss/python/langchain/overview",),
        bs_kwargs={"parse_only": bs4.SoupStrainer(id="content")}))
    clean_pdf = RunnableLambda(apply_func_to_all_docs(clean_pdf_text))
    clean_html = RunnableLambda(apply_func_to_all_docs(clean_html_text))
    normalize_all = RunnableLambda(apply_func_to_all_docs(normalize_text))

    # 4. КОМПОЗИЦИЯ ЦЕПОЧКИ
    chain = (
            RunnableParallel(pdf=load_pdf | clean_pdf,
                             html=load_html | clean_html)
            | RunnableLambda(lambda x: x["pdf"] + x["html"])
            | normalize_all
    )

    # 5.1 ПРОСТОЙ ВЫЗОВ
    result = chain.invoke(None)

    # # 5.2 АСИНХРОННЫЙ ВЫЗОВ
    # import asyncio
    # async def load_and_split_all_docs():
    #     return await chain.ainvoke(None)
    # result = asyncio.run(load_and_split_all_docs())

    # 6. Смотрим результат
    for doc in result:
        print(doc.page_content[:50])
        print('Источник:', doc.metadata['source'], '\n')


if __name__ == "__main__":
    main()
