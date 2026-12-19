from typing import List
from .models import Chunk, LogicalDocument

# all-MiniLM-L6-v2 only reads the first 256 tokens of a text (about 190 words).
# Anything longer is silently cut off before it is embedded, so keep chunks below that.
CHUNK_WORDS = 180
OVERLAP_WORDS = 40


def chunk_document(doc: LogicalDocument, size: int = CHUNK_WORDS,
                   overlap: int = OVERLAP_WORDS) -> List[Chunk]:
    """Split one logical document into overlapping word windows.

    Every word remembers which page it came from, so each chunk knows its exact
    first and last page (the notebook could only estimate this).
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    words, word_pages = [], []
    for page in doc.pages:
        page_words = page.text.split()
        words.extend(page_words)
        word_pages.extend([page.page_num] * len(page_words))

    chunks: List[Chunk] = []
    step = size - overlap
    for start in range(0, max(len(words), 1), step):
        end = min(start + size, len(words))
        if start >= end:
            break
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}_chunk_{len(chunks)}",
            doc_id=doc.doc_id,
            doc_type=doc.doc_type,
            text=" ".join(words[start:end]),
            page_start=word_pages[start],
            page_end=word_pages[end - 1],
        ))
        if end == len(words):
            break
    return chunks


def chunk_all(docs: List[LogicalDocument], **kwargs) -> List[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, **kwargs)]
