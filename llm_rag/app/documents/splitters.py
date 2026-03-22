# 3.4 Параметры чанкинга 2 из 11 шагов пройдено
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter, TokenTextSplitter, HTMLHeaderTextSplitter


def text_text_splitter(text) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    return splitter.split_text(text)


def token_text_splitter(text) -> list[str]:
    splitter = TokenTextSplitter(chunk_size=200, chunk_overlap=20, encoding_name="cl100k_base")
    return splitter.split_text(text)


def html_semantic_text_splitter(text) -> list[str]:
    splitter = HTMLHeaderTextSplitter(
        headers_to_split_on=[("h1", "Header 1"), ("h2", "Header 2"), ("h3", "Header 3")],
    )
    return splitter.split_text(text)


if __name__ == "__main__":
    resp = requests.get("https://ashatilovdev.medium.com/")

    raw_text = resp.text

    text_splitter = text_text_splitter(raw_text)

    print("*** text_text_splitter")
    print(text_splitter)

    text_splitter = token_text_splitter(raw_text)

    print("*** token_text_splitter")
    print(text_splitter)

    text_splitter = html_semantic_text_splitter(raw_text)

    print("*** html_semantic_text_splitter")
    print(text_splitter)