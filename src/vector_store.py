import json
from collections import Counter
import faiss
import numpy as np
from config import INDEX_DIR


class VectorStore:
    """FAISS exact-search index + JSON sidecar holding chunk text/metadata."""

    def __init__(self, index_dir=INDEX_DIR):
        self.index_path = index_dir / "faiss.index"
        self.meta_path = index_dir / "chunks.json"
        self.index = None
        self.chunks: list[dict] = []
        self._load()

    def _load(self):
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self.chunks = json.loads(self.meta_path.read_text())

    def save(self):
        faiss.write_index(self.index, str(self.index_path))
        self.meta_path.write_text(json.dumps(self.chunks))

    def has_document(self, source: str) -> bool:
        return any(c["source"] == source for c in self.chunks)

    def add(self, chunks: list[dict], vectors: np.ndarray):
        if self.index is None:
            self.index = faiss.IndexFlatIP(vectors.shape[1])  # inner product
        self.index.add(vectors)
        self.chunks.extend(chunks)
        self.save()

    def search(self, query_vec: np.ndarray, k: int) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        scores, ids = self.index.search(query_vec.reshape(1, -1), min(k, self.index.ntotal))
        return [{**self.chunks[i], "score": float(s)}
                for s, i in zip(scores[0], ids[0]) if i != -1]

    def documents(self) -> dict[str, int]:
        """source filename -> number of chunks."""
        return dict(Counter(c["source"] for c in self.chunks))

    def get_chunks(self, source: str) -> list[dict]:
        """All chunks of one document, in original order."""
        return [c for c in self.chunks if c["source"] == source]