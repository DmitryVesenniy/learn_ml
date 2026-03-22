from elasticsearch import Elasticsearch
from langchain_huggingface import HuggingFaceEmbeddings

es = Elasticsearch("http://localhost:9200")
embed = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

docs = ["текст 1", "текст 2", "текст 3"]


"""
# Создаём индекс
curl -X PUT "http://localhost:9200/my_index" \
  -H "Content-Type: application/json" \
  -d '{
    "mappings": {
      "properties": {
        "text": { "type": "text" },
        "embedding": { "type": "dense_vector", "dims": 384 }
      }
    }
  }'
"""


def index_docs():
    # Elasticsearch/OpenSearch поддерживают BM25 и dense‑vectors одновременно.
    for i, text in enumerate(docs):
        vec = embed.embed_documents([text])[0]
        es.index(
            index="my_index",
            id=str(i),
            document={"text": text, "embedding": vec}
        )


def search_docs(query: str):
    query_vec = embed.embed_query(query)

    response = es.search(
        index="my_index",
        query={
            "bool": {
                "should": [
                    {"match": {"text": query}},  # BM25
                    {
                        "script_score": {
                            "query": {"match_all": {}},
                            "script": {
                                "source": "cosineSimilarity(params.query_vector, 'embedding') + 1.0",
                                "params": {"query_vector": query_vec}
                            }
                        }
                    }
                ]
            }
        }
    )

    return response


if __name__ == "__main__":
    res = search_docs("как приготовить борщ")
    print(res)

