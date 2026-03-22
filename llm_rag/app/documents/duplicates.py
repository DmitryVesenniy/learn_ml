import re
import hashlib
from typing import List

import numpy as np

import bs4
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings


def is_meaningful(text: str, threshold: float = 0.5) -> bool:
    if not text:
        return False
    ratio = sum(ch.isalpha() for ch in text) / len(text)
    return ratio > threshold


def is_table_row(text: str) -> bool:
    return bool(re.search(r'\|.*\|', text)) or \
           bool(re.search(r'\t{2,}', text)) or \
           bool(re.search(r'^\s*[\w\s]+\s{2,}[\w\s]+', text))


def filter_and_dedup(docs: List[Document], min_length: int = 30) -> List[Document]:
    """
    Вычислить хэш каждого чанка (например, MD5 или SHA1 строки). Затем найти дубли по совпадению хэша. Это быстрый способ и займет O(n) памяти для хэшей.
    :param docs:
    :param min_length:
    :return:
    """
    unique_hashes = set()
    filtered = []
    stats = {'duplicates': 0, 'too_short': 0, 'empty': 0}
    for doc in docs:
        text = doc.page_content.strip()

        if not text:
            stats['empty'] += 1
            continue

        if len(text) < min_length and not is_table_row(text):
            stats['too_short'] += 1
            continue

        if is_meaningful(text):
            stats['empty'] += 1
            continue

        h = hashlib.md5(text.encode('utf-8')).hexdigest()
        if h in unique_hashes:
            stats['duplicates'] += 1
            continue
        unique_hashes.add(h)
        filtered.append(doc)

    print(f"Первоначально: {len(docs)} чанков")
    print(f"Удалено дубликатов: {stats['duplicates']}, слишком коротких: {stats['too_short']}, пустых: {stats['empty']}")
    print(f"Осталось: {len(filtered)} чанков")
    return filtered


def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))


def dedupe_by_embedding(docs: List[Document], embedding_model, threshold: float = 0.95) -> List[Document]:
    # создаём векторное хранилище
    vector_store = InMemoryVectorStore(embedding=embedding_model)
    kept_docs = []
    embeddings = []

    for doc in docs:
        text = doc.page_content.strip()
        if not text:
            continue

        emb = embedding_model.embed_documents([text])[0]

        if not embeddings:
            vector_store.add_documents([doc])
            embeddings.append(emb)
            kept_docs.append(doc)
            continue

        # делаем similarity search вручную: можно просто сравнить со всеми
        sims = [cosine_similarity(np.array(emb), np.array(e)) for e in embeddings]
        max_sim = max(sims)
        if max_sim < threshold:
            vector_store.add_documents([doc])
            embeddings.append(emb)
            kept_docs.append(doc)
        else:
            print(f"Пропускаем дубликат (по embedding): '{text[:50]}...' с sim = {max_sim}")

    return kept_docs


if __name__ == '__main__':
    load_pdf = PyMuPDFLoader("/Users/dmitrijvesennij/Downloads/Telegram Lite/tinyml-kniga-receptov.pdf")
    load_html = WebBaseLoader(
        web_paths=("https://docs.langchain.com/oss/python/langchain/overview",),
        bs_kwargs={"parse_only": bs4.SoupStrainer(id="content")})

    docs = load_pdf.load()
    docs.extend(load_html.load())

    print("######### фильтрация по хешу ##########")
    cleaned_docs = filter_and_dedup(docs)
    print(len(cleaned_docs))

    print("######### фильтрация по Embeddings ##########")
    embed_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    cleaned_docs = dedupe_by_embedding(docs, embed_model)
    print(len(cleaned_docs))