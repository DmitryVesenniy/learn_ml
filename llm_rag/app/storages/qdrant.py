from langchain_community.vectorstores import FAISS
from langchain_qdrant import QdrantVectorStore

from embedding import local_embed_model
from loader import load_pdf
from splitter import split_docs


def qdrant():
    docs = split_docs(load_pdf('/Users/dmitrijvesennij/Downloads/Telegram Lite/flutter-and-dart.pdf'))

    vector_store = QdrantVectorStore.from_documents(
        docs,
        local_embed_model,
        url="http://localhost:6333", # если не меняли, аргумент не обязателен
        collection_name="my_documents"
    )

    query = "How to implement code for the Android platform in Flutter?"
    docs_found = vector_store.similarity_search(query, k=2)

    for doc in docs_found:
        print(">>> ", doc.metadata)
        print("    ", doc.page_content)


if __name__ == "__main__":
    qdrant()