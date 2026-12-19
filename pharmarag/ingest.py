import io
from typing import List

import pymupdf

from .models import Page


def ocr_available() -> bool:
    """True if pytesseract AND the Tesseract program are installed."""
    try:
        import pytesseract
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _ocr_page(page) -> str:
    """Read a scanned page: render it as an image, then let Tesseract read the image."""
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=300)  # higher dpi = sharper image = better OCR
    return pytesseract.image_to_string(Image.open(io.BytesIO(pix.tobytes("png"))))


def extract_pages(pdf_path) -> List[Page]:
    """Text layer when the page has one; OCR when it is a scanned image."""
    can_ocr = None  # checked only if we meet a scanned page
    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc):
            text, used_ocr = page.get_text(), False
            if not text.strip():
                if can_ocr is None:
                    can_ocr = ocr_available()
                if can_ocr:
                    text, used_ocr = _ocr_page(page), True
                else:
                    print(f"Page {i + 1} looks scanned, but Tesseract isn't installed: skipping it.")
            pages.append(Page(page_num=i + 1, text=text, ocr=used_ocr))
    if not any(p.text.strip() for p in pages):
        raise ValueError("No text could be extracted from this PDF "
                         "(if it is scanned, install Tesseract for OCR).")
    return pages
