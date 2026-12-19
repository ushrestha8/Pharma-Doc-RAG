import numpy as np

from pharmarag.models import Chunk
from pharmarag.retriever import Retriever, route_query


class FakeEmbedder:
    VOCAB = ["lot", "number", "gamma", "carton", "iso", "audit", "letter", "storage"]

    def encode(self, texts):
        rows = []
        for text in texts:
            words = text.lower().split()
            v = np.array([words.count(w) for w in self.VOCAB], dtype="float32") + 1e-3
            rows.append(v / np.linalg.norm(v))
        return np.vstack(rows)


CHUNKS = [
    Chunk("c0", "d0", "Cover Letter", "letter about storage", 1, 1),
    Chunk("c1", "d1", "Certificate Of Quality", "lot number gamma", 2, 3),
    Chunk("c2", "d2", "Packaging Specification", "carton carton lot", 4, 4),
    Chunk("c3", "d3", "Supplier Qualification", "iso audit", 7, 7),
]


def make_retriever():
    r = Retriever(embedder=FakeEmbedder())
    r.build(CHUNKS)
    return r


def test_best_match_comes_first_with_a_cosine_score():
    results = make_retriever().search("what is the lot number", k=2)
    assert results[0][0].chunk_id == "c1"
    assert -1.0 <= results[0][1] <= 1.0
    assert results[0][1] >= results[1][1]


def test_filter_by_document_type():
    results = make_retriever().search("lot number", k=4, doc_type="Packaging Specification")
    assert [c.chunk_id for c, _ in results] == ["c2"]


class FakeLLM:
    def __init__(self, answer):
        self.answer = answer

    def chat(self, prompt, **kwargs):
        return self.answer


def test_routing_picks_a_known_type_or_searches_everything():
    types = make_retriever().doc_types
    assert route_query("lot number?", types, FakeLLM("Certificate of Quality")) == "Certificate Of Quality"
    assert route_query("summary?", types, FakeLLM("Other")) is None
    assert route_query("chain?", types, FakeLLM("Chain Of Custody")) is None  # not in this PDF
    assert route_query("anything", types, llm=None) is None