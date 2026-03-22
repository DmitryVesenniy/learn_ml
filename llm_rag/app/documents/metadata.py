# 3.3 Подготовка данных для RAG
# Извлечение метаданных (источник/страница)

from langchain_core.documents import Document


def set_document_metadata():
    pages = ['text from page 1', 'text from page 2', 'text from page 3']

    docs = []
    for page_num, page_text in enumerate(pages, start=1):
        doc = Document(page_content=page_text, metadata={"source": 'file_name', "page": page_num})
        docs.append(doc)

    return docs


def add_table_metadata(doc, table_info):
    doc.metadata.update({
        'content_type': 'table',
        'table_name': table_info.get('title', 'Unknown'),
        'columns': list(table_info.get('columns', [])),
        'row_count': table_info.get('rows', 0),
        'table_context': table_info.get('preceding_text', ''),
    })


def main():
    docs = set_document_metadata()

    for i, doc in enumerate(docs):
        add_table_metadata(doc, {"title": "Learn", "rows": i})
        print("doc: ", doc)


if __name__ == "__main__":
    main()
