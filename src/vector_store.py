from typing import Any
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class FaissVectorStore:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name)
        self.index: faiss.IndexFlatIP | None = None
        self.records: list[dict[str, Any]] = []

    def build_index(self, records: list[dict[str, Any]]) -> None:
        self.records = records
        texts = [r["text"] for r in records]
        emb = self.encoder.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb)

    def search(self, query: str, top_k: int = 4, min_score: float = 0.25) -> list[dict[str, Any]]:
        if self.index is None or not self.records or not query.strip():
            return []
        q_vec = self.encoder.encode([query.strip()], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
        k = min(top_k, len(self.records))
        scores, indices = self.index.search(q_vec, k)
        out: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            s = float(score)
            if s >= min_score:
                item = dict(self.records[int(idx)])
                item["similarity_score"] = round(s, 4)
                out.append(item)
        return out
