from typing import List, Optional, Tuple

import faiss
import numpy as np

from .classify import clean_label
from .models import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    """Turns text into vectors. Loads the model only the first time it is needed."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model_name = model_name
        self._model = None

    def encode(self, texts: List[str]) -> np.ndarray:
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name, device="cpu")
        # normalize_embeddings=True makes every vector length 1, so the inner
        # product FAISS computes below IS the cosine similarity.
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(vectors, dtype="float32")


class Retriever:
    def __init__(self, embedder=None):
        self.embedder = embedder or Embedder()
        self.chunks: List[Chunk] = []
        self.index = None

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        vectors = self.embedder.encode([c.text for c in chunks])
        self.index = faiss.IndexFlatIP(vectors.shape[1])  # exact search, inner product
        self.index.add(vectors)

    @property
    def doc_types(self) -> List[str]:
        return sorted({c.doc_type for c in self.chunks})

    def search(self, query: str, k: int = 4,
               doc_type: Optional[str] = None) -> List[Tuple[Chunk, float]]:
        """Return the k most similar chunks with their cosine similarity (-1 to 1).

        If doc_type is given, only chunks of that type are returned. We rank all
        chunks and then filter, which is exact and plenty fast for a few thousand chunks.
        """
        if self.index is None or not self.chunks:
            return []
        query_vec = self.embedder.encode([query])
        scores, ids = self.index.search(query_vec, len(self.chunks))
        results = []
        for score, i in zip(scores[0], ids[0]):
            chunk = self.chunks[i]
            if doc_type is None or chunk.doc_type == doc_type:
                results.append((chunk, float(score)))
            if len(results) == k:
                break
        return results


ROUTE_PROMPT = """A user is asking about a bundle of pharmaceutical documents.
Which ONE of these document types most likely contains the answer?
{types}

Question: "{query}"

Respond with ONLY the document type name, or "Other" if it is unclear or could be in several."""


def route_query(query: str, doc_types: List[str], llm=None) -> Optional[str]:
    """Guess which document type to search. None means: search everything."""
    if llm is None or not doc_types:
        return None
    try:
        types = "\n".join(f"- {t}" for t in doc_types)
        label = clean_label(llm.chat(ROUTE_PROMPT.format(types=types, query=query), max_tokens=20))
    except Exception as exc:
        print(f"Routing failed, searching everything: {exc}")
        return None
    return label if label in doc_types and label != "Other" else None
