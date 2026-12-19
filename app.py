"""Gradio web app.  Run:  python app.py   then open http://localhost:7860"""

from pathlib import Path

import gradio as gr

from pharmarag.llm import LLM
from pharmarag.models import DOC_TYPES
from pharmarag.pipeline import RAGPipeline
from pharmarag.retriever import Embedder

SAMPLE_PDF = Path(__file__).parent / "data" / "sample" / "sample_pharma_packet.pdf"
SCANNED_PDF = SAMPLE_PDF.with_name("sample_pharma_packet_scanned.pdf")
EXAMPLES = [
    "What is the lot number and expiration date?",
    "What sterilization method and dose were used?",
    "Can this bag be autoclaved?",
    "Is the product free of animal-origin materials?",
]

LLM_CLIENT = LLM()
EMBEDDER = Embedder()  # one copy of the embedding model, shared by all visitors

# Hugging Face's free tier runs Gradio Spaces on "ZeroGPU", which refuses to start
# unless at least one function is marked with @spaces.GPU. Our models run on CPU
# (embeddings) or a hosted API (LLM), so we mark a function that is never called.
# (Marked functions run in a separate process, so our real code must NOT be marked,
# or the processed PDF would be lost when that process ends.)
try:
    import spaces

    @spaces.GPU
    def _zerogpu_startup_check():
        return None
except ImportError:  # running locally: nothing to do
    pass


def process(pdf_path, rag):
    """Each visitor gets their own pipeline (kept in gr.State), so uploads don't collide."""
    if not pdf_path:
        return "Upload a PDF or click **Use sample PDF**.", "", rag
    rag = RAGPipeline(llm=LLM_CLIENT, embedder=EMBEDDER)
    try:
        stats = rag.load_pdf(pdf_path)
    except Exception as exc:
        return f"Could not read that PDF: {exc}", "", None
    ocr_note = f" ({stats['ocr_pages']} scanned pages read with OCR)" if stats["ocr_pages"] else ""
    status = (f"**Processed {Path(pdf_path).name}**: {stats['pages']} pages{ocr_note}, "
              f"{stats['documents']} documents, {stats['chunks']} chunks in {stats['seconds']}s")
    structure = "\n".join(
        f"- **{d.doc_type}**: page {d.page_start}" if d.page_start == d.page_end
        else f"- **{d.doc_type}**: pages {d.page_start}-{d.page_end}"
        for d in rag.docs)
    return status, structure, rag


def format_answer(answer) -> str:
    if not answer.sources:
        return answer.text
    lines = [answer.text, "", "**Sources**"]
    for n, (chunk, score) in enumerate(answer.sources, start=1):
        pages = (f"p. {chunk.page_start}" if chunk.page_start == chunk.page_end
                 else f"pp. {chunk.page_start}-{chunk.page_end}")
        lines.append(f"[{n}] {chunk.doc_type}, {pages} (similarity {score:.2f})")
    lines.append(f"\n_Searched: {answer.routed_to or 'all document types'}_")
    return "\n".join(lines)


def chat(message, history, rag, doc_filter, auto_route, k):
    if not message or not message.strip():
        return history, ""
    if rag is None:
        rag = RAGPipeline()  # empty: replies "Please upload and process a PDF first."
    doc_type = None if doc_filter == "All" else doc_filter
    answer = rag.ask(message, k=int(k), doc_type=doc_type, auto_route=auto_route)
    history = history + [{"role": "user", "content": message},
                         {"role": "assistant", "content": format_answer(answer)}]
    return history, ""


with gr.Blocks(title="Pharma Document Q&A") as demo:
    rag_state = gr.State(None)
    gr.Markdown("# Pharmaceutical Document Q&A\n"
                "Upload a multi-document supplier PDF. The app splits it into its documents "
                "(certificate, packaging spec, declarations...), indexes them, and answers "
                "questions with page citations. Scanned pages are read with OCR.\n\n"
                "_Processing takes about 20-40 seconds: every page is classified by an LLM._")
    with gr.Row():
        with gr.Column(scale=1):
            pdf = gr.File(label="PDF", file_types=[".pdf"], type="filepath")
            with gr.Row():
                process_btn = gr.Button("Process PDF", variant="primary")
                sample_btn = gr.Button("Use sample PDF")
                scanned_btn = gr.Button("Use scanned sample (OCR)")
            status = gr.Markdown("No document loaded yet.")
            structure = gr.Markdown()
            with gr.Accordion("Retrieval settings", open=False):
                doc_filter = gr.Dropdown(["All"] + DOC_TYPES, value="All", label="Only search this document type")
                auto_route = gr.Checkbox(False, label="Let the LLM pick the document type (with safety net)")
                k = gr.Slider(1, 8, value=4, step=1, label="Passages to retrieve")
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(height=480, label="Answers")
            question = gr.Textbox(placeholder="Ask about the document...", label="Question")
            gr.Examples(EXAMPLES, inputs=question)

    process_btn.click(process, inputs=[pdf, rag_state], outputs=[status, structure, rag_state])
    sample_btn.click(lambda: str(SAMPLE_PDF), outputs=pdf).then(process, inputs=[pdf, rag_state], outputs=[status, structure, rag_state])
    scanned_btn.click(lambda: str(SCANNED_PDF), outputs=pdf).then(process, inputs=[pdf, rag_state], outputs=[status, structure, rag_state])
    question.submit(chat, inputs=[question, chatbot, rag_state, doc_filter, auto_route, k], outputs=[chatbot, question])


if __name__ == "__main__":
    demo.launch(ssr_mode=False)
