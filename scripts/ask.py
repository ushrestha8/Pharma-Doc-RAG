"""Ask the sample PDF a question from the terminal.

Usage:  python scripts/ask.py "What sterilization dose was used?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pharmarag.llm import LLM
from pharmarag.pipeline import RAGPipeline

PDF = Path(__file__).resolve().parent.parent / "data" / "sample" / "sample_pharma_packet.pdf"

question = " ".join(sys.argv[1:]) or "What is the lot number?"
rag = RAGPipeline(llm=LLM())
print("Loading:", rag.load_pdf(PDF))
answer = rag.ask(question)
print("\nQ:", question)
print("Searched:", answer.routed_to or "all document types")
print("\nA:", answer.text)
print("\nSources:")
for n, (chunk, score) in enumerate(answer.sources, start=1):
    print(f"  [{n}] {chunk.doc_type}, pages {chunk.page_start}-{chunk.page_end} (similarity {score:.2f})")
