from langchain_core.documents import Document
from langchain_text_splitters import TokenTextSplitter


def split_docs(docs: list[Document], chunk_size: int = 600) -> list[Document]:
    text_splitter = TokenTextSplitter(encoding_name="cl100k_base", chunk_size=chunk_size, chunk_overlap=20)
    _docs = text_splitter.split_documents(docs)

    return _docs