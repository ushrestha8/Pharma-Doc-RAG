from conftest import SAMPLE_PDF
from pharmarag.classify import clean_label, obvious_type, segment
from pharmarag.ingest import extract_pages


class FakeLLM:
    """Stands in for Mistral so tests run fast and offline."""
    def __init__(self, answers):
        self.answers = iter(answers)

    def chat(self, prompt, **kwargs):
        return next(self.answers)


def test_clean_label_handles_messy_model_output():
    assert clean_label("**Certificate of Quality**.") == "Certificate Of Quality"
    assert clean_label("BSE/TSE Declaration") == "Bse/Tse Declaration"
    assert clean_label("no idea") == "Other"


def test_letter_rule_skips_the_model():
    assert obvious_type("To Whom It May Concern, ... Sincerely, Dana") == "Cover Letter"
    assert obvious_type("CERTIFICATE OF QUALITY Lot number: NW2405-117") is None


def test_consecutive_pages_of_same_type_are_merged():
    # Page 1 is caught by the cover-letter rule, so the model is only asked about pages 2-8.
    llm = FakeLLM(["Certificate of Quality", "Certificate of Quality",
                   "Packaging Specification", "BSE/TSE Declaration", "Material Description",
                   "Supplier Qualification", "Chain of Custody"])
    docs = segment(extract_pages(SAMPLE_PDF), llm)
    assert len(docs) == 7
    assert docs[0].doc_type == "Cover Letter"
    assert (docs[1].doc_type, docs[1].page_start, docs[1].page_end) == ("Certificate Of Quality", 2, 3)


def test_keyword_fallback_works_without_an_llm():
    docs = segment(extract_pages(SAMPLE_PDF), llm=None)
    assert [d.doc_type for d in docs] == [
        "Cover Letter", "Certificate Of Quality", "Packaging Specification",
        "Bse/Tse Declaration", "Material Description", "Supplier Qualification",
        "Chain Of Custody"]