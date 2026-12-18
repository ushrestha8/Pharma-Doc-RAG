import io
from typing import List
import pymupdf
from .models import Page

def _ocr_page(page) -> str:
    """Only used for scanned pages. Needs Tesseract installed, otherwise skipped."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError:
        return ""
    try:
        pix = page.get_pixmap(dpi=200)
        return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))
    except Exception as exc:
        print(f"OCR failed on page {page.number + 1}: {exc}")
        return ""

def extract_pages(pdf_path) -> List[Page]:
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text()
            if not text.strip():
                text = _ocr_page(page)
            pages.append(Page(page_num=i + 1, text=text))
    if not any(p.text.strip() for p in pages):
        raise ValueError("No text could be extracted from this PDF.")
    return pages