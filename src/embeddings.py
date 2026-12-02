import numpy as np
import requests
from config import OLLAMA_URL, EMBED_MODEL, EMBED_BATCH_SIZE


def _embed_batch(texts: list[str]) -> list[list[float]]:
    try:
        r = requests.post(f"{OLLAMA_URL}/api/embed",
                          json={"model": EMBED_MODEL, "input": texts}, timeout=120)
        r.raise_for_status()
    except requests.ConnectionError:
        raise RuntimeError("Can't reach Ollama. Is it running? (`ollama serve`)")
    except requests.HTTPError as e:
        raise RuntimeError(f"Ollama embedding error: {e.response.text}")
    return r.json()["embeddings"]


def embed_texts(texts: list[str], kind: str = "document") -> np.ndarray:
    """Embed texts -> float32 array (n, dim), L2-normalized so dot product = cosine.
    nomic-embed-text expects a task prefix: 'search_document: ' or 'search_query: '."""
    prefix = "search_query: " if kind == "query" else "search_document: "
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = [prefix + t for t in texts[i:i + EMBED_BATCH_SIZE]]
        vectors.extend(_embed_batch(batch))
    arr = np.array(vectors, dtype="float32")
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr