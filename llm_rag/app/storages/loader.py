from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


def load_pdf(file_path: str) -> list[Document]:
    loader = PyMuPDFLoader(
        file_path=file_path,
        # mode="page",  # "page" или "single"
        # extract_images=False,  # извлечение изображений
        # extract_tables="markdown",  # извлечение таблиц в формате markdown
    )

    docs = []
    for doc in loader.lazy_load():
        docs.append(doc)

    return docs