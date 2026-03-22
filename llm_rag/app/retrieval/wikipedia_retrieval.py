import wikipediaapi
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from pydantic import PrivateAttr


class WikipediaAPIRetriever(BaseRetriever):
    _top_k: int = PrivateAttr()
    _wiki: wikipediaapi.Wikipedia = PrivateAttr()

    def __init__(self, lang="ru", user_agent="MyRAGBot/1.0", top_k=2, **kwargs):
        super().__init__(**kwargs)
        self._top_k = top_k
        self._wiki = wikipediaapi.Wikipedia(
            language=lang,
            user_agent=user_agent
        )

    def _get_relevant_documents(self, query, run_manager=None):
        # Пробуем найти страницу по точному названию
        page = self._wiki.page(query)

        if not page.exists():
            return []

        docs = [
            Document(
                page_content=page.summary,
                metadata={"title": page.title, "fullurl": page.fullurl}
            )
        ]

        return docs[:self._top_k]

    async def _aget_relevant_documents(self, query, run_manager=None):
        return self._get_relevant_documents(query)


retriever = WikipediaAPIRetriever()


# Функция для форматирования документов
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def main():
    prompt = ChatPromptTemplate.from_template(
        "Ответь на вопрос, используя только следующий контекст:\nКонтекст: {context}\nВопрос: {question}\nОтвет:")

    chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
    )

    response = chain.invoke("Наполеон Бонапарт")
    print(response)


if __name__ == "__main__":
    main()
