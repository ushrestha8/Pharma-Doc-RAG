from pharmarag.chunking import chunk_all, chunk_document
from pharmarag.models import LogicalDocument, Page


def make_doc(words_per_page):
    """A fake document whose words say which page they are on: p1w0 p1w1 ..."""
    pages = [Page(n, " ".join(f"p{n}w{i}" for i in range(count)))
             for n, count in enumerate(words_per_page, start=1)]
    return LogicalDocument("doc_0", "Certificate Of Quality", pages)


def test_short_document_is_one_chunk():
    chunks = chunk_document(make_doc([50]))
    assert len(chunks) == 1
    assert (chunks[0].page_start, chunks[0].page_end) == (1, 1)


def test_chunks_overlap_and_cover_every_word():
    chunks = chunk_document(make_doc([100, 100, 100]), size=100, overlap=20)
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert chunks[-1].text.split()[-1] == "p3w99"


def test_page_numbers_are_exact():
    chunks = chunk_document(make_doc([100, 100, 100]), size=100, overlap=20)
    for chunk in chunks:
        words = chunk.text.split()
        assert chunk.page_start == int(words[0].split("w")[0][1:])
        assert chunk.page_end == int(words[-1].split("w")[0][1:])


def test_chunks_keep_their_document_type():
    chunks = chunk_all([make_doc([300])])
    assert all(c.doc_type == "Certificate Of Quality" for c in chunks)
    assert all(len(c.text.split()) <= 180 for c in chunks)
