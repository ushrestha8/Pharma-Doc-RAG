from conftest import SAMPLE_PDF
from pharmarag.ingest import extract_pages

def test_extracts_every_page_numbered_from_one():
    pages = extract_pages(SAMPLE_PDF)
    assert [p.page_num for p in pages] == list(range(1, 9))

def test_page_text_is_readable():
    pages = extract_pages(SAMPLE_PDF)
    assert "To Whom It May Concern" in pages[0].text
    assert "NW2405-117" in pages[1].text