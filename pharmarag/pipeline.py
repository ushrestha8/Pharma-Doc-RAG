import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from .chunking import chunk_all
from .classify import segment
from .ingest import extract_pages
from .models import Chunk, LogicalDocument
from .retriever import Retriever, route_query

# How much worse (in cosine similarity) the routed best match may be than the
# overall best match before we decide the router was wrong.
ROUTE_MARGIN = 0.05

ANSWER_PROMPT = """You answer questions about pharmaceutical supplier documents
(certificates of quality, packaging specifications, compliance declarations and similar).

Use ONLY the numbered sources below. After each fact, cite its source number like [1].
If the sources do not contain the answer, say "I couldn't find that in the document."
Do not guess.

Sources:
{context}

Question: {question}

Answer:"""


@dataclass
class Answer:
    text: str
    sources: List[Tuple[Chunk, float]] = field(default_factory=list)
    routed_to: Optional[str] = None  # None means all document types were searched


def build_context(results: List[Tuple[Chunk, float]]) -> str:
    parts = []
    for n, (chunk, _score) in enumerate(results, start=1):
        pages = (f"page {chunk.page_start}" if chunk.page_start == chunk.page_end
                 else f"pages {chunk.page_start}-{chunk.page_end}")
        parts.append(f"[{n}] ({chunk.doc_type}, {pages})\n{chunk.text}")
    return "\n\n".join(parts)


class RAGPipeline:
    """Glue for the whole system: load a PDF once, then ask it many questions."""

    def __init__(self, llm=None, embedder=None):
        self.llm = llm
        self.retriever = Retriever(embedder)
        self.docs: List[LogicalDocument] = []

    def load_pdf(self, path) -> dict:
        start = time.perf_counter()
        pages = extract_pages(path)
        self.docs = segment(pages, self.llm)
        chunks = chunk_all(self.docs)
        self.retriever.build(chunks)
        return {
            "pages": len(pages),
            "ocr_pages": sum(p.ocr for p in pages),
            "documents": len(self.docs),
            "chunks": len(chunks),
            "seconds": round(time.perf_counter() - start, 1),
        }

    def ask(self, question: str, k: int = 4, doc_type: Optional[str] = None,
            auto_route: bool = True) -> Answer:
        if not self.retriever.chunks:
            return Answer("Please upload and process a PDF first.")

        # 1. If the user picked a document type in the UI, respect it.
        if doc_type is not None:
            results = self.retriever.search(question, k=k, doc_type=doc_type)
            return self._generate(question, results, doc_type)

        # 2. Otherwise search everything, and optionally let the LLM route.
        results = self.retriever.search(question, k=k)
        routed_to = None
        if auto_route:
            guess = route_query(question, self.retriever.doc_types, self.llm)
            if guess is not None:
                routed = self.retriever.search(question, k=k, doc_type=guess)
                # Safety net: if the routed type's best match is clearly worse than
                # the overall best match, the router guessed wrong, so ignore it.
                if routed and routed[0][1] >= results[0][1] - ROUTE_MARGIN:
                    results, routed_to = routed, guess
        return self._generate(question, results, routed_to)

    def _generate(self, question: str, results, routed_to) -> Answer:
        """Ask the LLM to answer using only the retrieved chunks."""
        if self.llm is None:
            return Answer("(No LLM configured: showing the most relevant passages only.)",
                          results, routed_to)
        prompt = ANSWER_PROMPT.format(context=build_context(results), question=question)
        try:
            text = self.llm.chat(prompt, max_tokens=400).strip()
        except Exception as exc:
            text = f"The language model failed: {exc}"
        return Answer(text, results, routed_to)
