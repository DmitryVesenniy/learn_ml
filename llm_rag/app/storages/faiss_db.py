from langchain_community.vectorstores import FAISS

from embedding import local_embed_model
from loader import load_pdf
from splitter import split_docs


def faiss():
    docs = split_docs(load_pdf('/Users/dmitrijvesennij/Downloads/Telegram Lite/flutter-and-dart.pdf'))
    vector_store = FAISS.from_documents(docs, local_embed_model)

    query = "How to implement code for the Android platform in Flutter?"
    docs_found = vector_store.similarity_search(query, k=2)

    for doc in docs_found:
        print(">>> ", doc.metadata)
        print("    ", doc.page_content)

    # сохранение
    vector_store.save_local("index/my_faiss_index")

    # загрузка
    new_store = FAISS.load_local("index/my_faiss_index", local_embed_model, allow_dangerous_deserialization=True)


if __name__ == "__main__":
    faiss()
