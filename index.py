from functools import lru_cache
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np


class VectorStore:
    def __init__(self, chunks: list[dict[str, int | str]], min_similarity: float, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.chunks = chunks
        self.min_similarity = min_similarity
        self.embedder = self.get_embedder(model_name)
        self.index = self.build_index()
        self.last_closest: dict[str, int | str | float] | None = None

    @staticmethod
    @lru_cache(maxsize=1)
    def get_embedder(model_name: str) -> SentenceTransformer:
        """Loads and caches the embedding model on CPU (using local cache first)."""
        try:
            return SentenceTransformer(model_name, device="cpu", local_files_only=True)
        except OSError:
            return SentenceTransformer(model_name, device="cpu")

    def build_index(self) -> faiss.IndexFlatIP | None:
        """Builds a FAISS inner-product index from text chunks."""
        if not self.chunks:
            return None
        texts = [chunk["text"] for chunk in self.chunks]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return index

    def search_store(self, query: str, top_k: int = 4) -> list[dict[str, int | str | float]]:
        """Returns the top matching chunks above min_similarity for a query."""
        self.last_closest = None
        if not query or not query.strip() or self.index is None:
            return []
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_embedding = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True)
        query_embedding = np.ascontiguousarray(query_embedding, dtype=np.float32)
        scores, indices = self.index.search(query_embedding, top_k)

        if len(indices[0]) and indices[0][0] != -1:
            self.last_closest = {"chunk": self.chunks[indices[0][0]], "score": float(scores[0][0])}

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx != -1 and score >= self.min_similarity:
                results.append({"chunk": self.chunks[idx], "score": float(score)})
        return results
