import pytest
from conftest import ROOT

from pharmarag.ingest import extract_pages, ocr_available

SCANNED_PDF = ROOT / "data" / "sample" / "sample_pharma_packet_scanned.pdf"


@pytest.mark.skipif(not ocr_available(), reason="Tesseract is not installed")
def test_scanned_pages_are_read_with_ocr():
    pages = extract_pages(SCANNED_PDF)
    assert len(pages) == 8
    assert all(p.ocr for p in pages)
    assert "NW2405-117" in pages[1].text          # lot number on the certificate
    assert "whom it may concern" in pages[0].text.lower()
