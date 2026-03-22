from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

docs = ["текст 1", "текст 2", "текст 3"]

embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
bm25 = BM25Retriever.from_texts(docs)
vectorstore = FAISS.from_texts(docs, embed)
dense = vectorstore.as_retriever(search_kwargs={"k": 5})

hybrid = EnsembleRetriever(
    retrievers=[bm25, dense],
    weights=[0.5, 0.5] # можно настроить
)


def search_docs(query: str):
    results = hybrid.get_relevant_documents(query)

    for r in results:
        print(r.page_content)


if __name__ == "__main__":
    search_docs("как приготовить борщ")
