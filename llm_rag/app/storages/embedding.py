from typing import Final

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

local_embed_model: Final[Embeddings] = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")