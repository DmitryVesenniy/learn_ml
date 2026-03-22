from typing import Final

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.embeddings.st_embeddngs import ST_Embeddings

local_embed_model: Final[Embeddings] = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
open_api_embed_model: Final[Embeddings] = OpenAIEmbeddings(model="text-embedding-ada-002")
# Довольно хороший выбор кстати, судя по сравнительным тестам, можем посоветовать
alibaba_embeddings = ST_Embeddings("Alibaba-NLP/gte-multilingual-base")


def local_embedding():
    vector = local_embed_model.embed_query("Пример текста для эмбеддинга")
    print(len(vector), vector[:5])
    # вывод: 384 [-0.0026632877998054028, 0.09645242989063263, ...]


def open_api_embedding():
    vector = open_api_embed_model.embed_query("Пример текста для эмбеддинга")
    print(len(vector), vector[:5])
    # Вывод: 1536 [0.0123, -0.0345, ...]


if __name__ == "__main__":
    local_embedding()
