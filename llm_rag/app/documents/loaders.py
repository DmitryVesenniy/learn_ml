import bs4
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import TokenTextSplitter, RecursiveCharacterTextSplitter
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.support.wait import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager


# file: '/Users/dmitrijvesennij/courses/RAG Engineer PRO/01. LangChain_ c нуля до продакшн LLM-приложений/3. Retrieval-Augmented Generation (RAG)/3.2 Индексация документов – загрузка, разбиение, эмбеддинги/3.2 Шаг 1_enc.html'


def selenium_fetch(url: str) -> str:
    # Start Chrome in headless mode
    options = webdriver.ChromeOptions()
    options.add_argument("--headless=new")

    driver = webdriver.Chrome(
        service=Service(ChromeDriverManager().install()),
        options=options
    )

    try:
        driver.get(url)

        # Wait for a specific element to appear
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.CSS_SELECTOR, ".some-class"))
        )

        html = driver.page_source
        return html
    finally:
        driver.quit()


def load_pdf(file_path: str) -> list[Document]:
    loader = PyMuPDFLoader(
        file_path=file_path,
        # mode="page",  # "page" или "single"
        # extract_images=False,  # извлечение изображений
        # extract_tables="markdown",  # извлечение таблиц в формате markdown
    )

    docs = []
    for doc in loader.lazy_load():
        docs.append(doc)

    print(f"**** Загружено {len(docs)} страниц из PDF")
    print(f"**** Метаданные: {docs[0].metadata}")

    return docs


def load_web(url: str) -> list[Document]:
    loader = WebBaseLoader(url)
    docs = loader.load()

    print(f"**** Загружено документов: {len(docs)}")  # обычно 1
    print(f"**** Источник: {docs[0].metadata['source']}")
    print(f"**** Первые 2000 символов:\n{docs[0].page_content[:2000]}")

    return docs


def load_web_bs4(url: str) -> list[Document]:
    loader = WebBaseLoader(
        web_paths=(url, ),
        bs_kwargs={
            "parse_only": bs4.SoupStrainer(id="content")
        }
    )
    docs = loader.load()

    print(f"**** Загружено документов: {len(docs)}")  # обычно 1
    print(f"**** Источник: {docs[0].metadata['source']}")
    print(f"**** Первые 2000 символов:\n{docs[0].page_content[:2000]}")

    return docs


def load_web_with_js(url: str) -> list[Document]:
    loader = WebBaseLoader(
        web_paths=[url, ],
        fetch_fn=selenium_fetch
    )

    docs = loader.load()

    print(f"**** Загружено документов: {len(docs)}")  # обычно 1
    print(f"**** Источник: {docs[0].metadata['source']}")
    print(f"**** Первые 2000 символов:\n{docs[0].page_content[:2000]}")

    return docs


def chunks(docs: list[Document], chunk_size: int = 200) -> list[Document]:
    text_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=chunk_size, chunk_overlap=20)
    splitted_docs = text_splitter.split_documents(docs)

    print(f"**** Было документов: {len(docs)}, стало фрагментов: {len(splitted_docs)}")

    return splitted_docs

def recursive_character_splitter(docs: list[Document], chunk_size: int = 200):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=100)

    splitted_docs = text_splitter.split_documents(docs)

    print(f"Было документов: {len(docs)}, стало фрагментов: {len(splitted_docs)}")


if __name__ == "__main__":
    # load_pdf('/Users/dmitrijvesennij/Downloads/Telegram Lite/flutter-and-dart.pdf')
    # load_web("https://docs.langchain.com/oss/python/langchain/overview")
    # load_web_with_js("https://docs.langchain.com/oss/python/langchain/overview")
    docs = load_web_bs4("https://docs.langchain.com/oss/python/langchain/overview")
    chunks(docs)
    recursive_character_splitter(docs)