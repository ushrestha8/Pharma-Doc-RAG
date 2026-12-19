from dataclasses import dataclass
from typing import List, Optional

DOC_TYPES = [
    "Cover Letter", "Certificate Of Quality", "Packaging Specification",
    "Bse/Tse Declaration", "Material Description", "Supplier Qualification",
    "Chain Of Custody", "Other",
]

@dataclass
class Page:
    page_num: int              # starts at 1, like a PDF viewer
    text: str
    doc_type: Optional[str] = None
    ocr: bool = False          # True if the text came from OCR (scanned page)

@dataclass
class LogicalDocument:
    doc_id: str
    doc_type: str
    pages: List[Page]

    @property
    def page_start(self) -> int:
        return self.pages[0].page_num

    @property
    def page_end(self) -> int:
        return self.pages[-1].page_num

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_type: str
    text: str
    page_start: int
    page_end: int
