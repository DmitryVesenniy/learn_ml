from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer


class ST_Embeddings(Embeddings):
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name, trust_remote_code=True)
    def embed_documents(self, texts):
        return [self.model.encode(t, normalize_embeddings=True).tolist() for t in texts]
    def embed_query(self, text):
        return self.model.encode(text, normalize_embeddings=True).tolist()