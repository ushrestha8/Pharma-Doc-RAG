from conftest import SAMPLE_PDF
from test_retriever import FakeEmbedder

from pharmarag.pipeline import RAGPipeline


class RecordingLLM:
    """Fake model that remembers the prompts it was sent."""
    def __init__(self):
        self.prompts = []

    def chat(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if "Respond with ONLY the document type name" in prompt:
            return "Other"  # classification and routing: keep it simple
        return "The lot number is NW2405-117 [1]."


def test_ask_before_loading_a_pdf():
    assert "upload" in RAGPipeline().ask("anything").text.lower()


def test_end_to_end_answer_has_sources_and_numbered_context():
    llm = RecordingLLM()
    rag = RAGPipeline(llm=llm, embedder=FakeEmbedder())
    stats = rag.load_pdf(SAMPLE_PDF)
    assert stats["pages"] == 8

    answer = rag.ask("What is the lot number?", k=2)
    assert answer.text.startswith("The lot number")
    assert len(answer.sources) == 2
    assert "[1] (" in llm.prompts[-1] and "[2] (" in llm.prompts[-1]


def test_works_without_an_llm_by_returning_passages():
    rag = RAGPipeline(llm=None, embedder=FakeEmbedder())
    rag.load_pdf(SAMPLE_PDF)
    answer = rag.ask("lot number", k=3)
    assert len(answer.sources) == 3
    assert answer.routed_to is None


class WrongRouterLLM(RecordingLLM):
    """Routes every question to the Supplier Qualification page, like Mistral did."""
    def chat(self, prompt, **kwargs):
        if "most likely contains the answer" in prompt:
            return "Supplier Qualification"
        return super().chat(prompt, **kwargs)


def test_a_wrong_route_is_ignored_when_a_better_match_exists():
    rag = RAGPipeline(llm=WrongRouterLLM(), embedder=FakeEmbedder())
    rag.load_pdf(SAMPLE_PDF)
    answer = rag.ask("lot number", k=2)
    assert answer.routed_to is None  # fell back to searching everything
    assert answer.sources[0][0].doc_type != "Supplier Qualification"


def test_a_user_filter_is_always_respected():
    rag = RAGPipeline(llm=None, embedder=FakeEmbedder())
    rag.load_pdf(SAMPLE_PDF)
    answer = rag.ask("lot number", doc_type="Chain Of Custody")
    assert all(c.doc_type == "Chain Of Custody" for c, _ in answer.sources)
