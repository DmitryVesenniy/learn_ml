import math
from collections import Counter


class BM25:
    def __init__(self, documents, k=1.5, b=0.75):
        self.documents = documents
        self.k = k
        self.b = b

        # токенизация
        self.tokenized_docs = [doc.split() for doc in documents]

        # длины документов
        self.doc_lengths = [len(doc) for doc in self.tokenized_docs]
        self.avg_doc_len = sum(self.doc_lengths) / len(self.doc_lengths)

        # частоты слов в документах
        self.term_freqs = [Counter(doc) for doc in self.tokenized_docs]

        # документная частота (сколько документов содержат слово)
        self.doc_freqs = Counter()
        for doc in self.tokenized_docs:
            for term in set(doc):
                self.doc_freqs[term] += 1

        self.N = len(documents)

    def idf(self, term):
        # классическая формула BM25 IDF
        df = self.doc_freqs.get(term, 0)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def score(self, query, index):
        score = 0.0
        doc = self.tokenized_docs[index]
        doc_len = self.doc_lengths[index]
        tf = self.term_freqs[index]

        for term in query.split():
            if term not in tf:
                continue

            term_freq = tf[term]
            idf = self.idf(term)

            numerator = term_freq * (self.k + 1)
            denominator = term_freq + self.k * (1 - self.b + self.b * doc_len / self.avg_doc_len)

            score += idf * (numerator / denominator)

        return score

    def search(self, query, top_k=5):
        scores = [(i, self.score(query, i)) for i in range(self.N)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


if __name__ == "__main__":
    docs = [
        "как приготовить борщ",
        "рецепт борща со свеклой",
        "как сварить суп",
        "борщ рецепт классический"
    ]

    bm25 = BM25(docs)

    query = "рецепт борща"
    results = bm25.search(query)

    for idx, score in results:
        print(f"Документ: {docs[idx]} | score={score:.4f}")
