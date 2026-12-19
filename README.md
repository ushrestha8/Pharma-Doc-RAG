# Pharmaceutical Document Q&A (RAG)

I started this project during my externship with Pfizer. Supplier quality packets come in as one long PDF with a cover letter, a certificate of quality, a packaging spec, compliance declarations and more all stuck together. Finding one answer, like *"can this bag be autoclaved?"*, means scrolling through all of it. I wanted to just ask the PDF and get an answer I could check.

**[▶ Try the live demo](https://huggingface.co/spaces/ushrestha8/pharma-doc-rag)** (click "Use sample PDF", or "Use scanned sample" to see OCR in action. If nobody has used it in a while, it takes about a minute to wake up.)

![App screenshot](docs/Screenshot.png)

## What it does

1. Reads the PDF. Many supplier documents are scans with no real text, so those pages go through OCR (Tesseract).
2. Works out which document each page belongs to (8 types, like Certificate of Quality or BSE/TSE Declaration).
3. Splits each document into small chunks and remembers the exact pages they came from.
4. Finds the chunks most similar to your question (sentence-transformers + FAISS).
5. Has an LLM answer **only** from those chunks, cite them like [1], and say "I couldn't find that" instead of guessing.

**Built with:** Python, PyMuPDF, Tesseract OCR, sentence-transformers, FAISS, Mistral-7B (through Ollama on my laptop), Gradio, pytest

## How well it works

I wrote 21 test questions for the sample packet, including 2 whose answers aren't in it, and scored each part of the pipeline separately (`python eval/run_eval.py`).

| | Mistral-7B on my laptop | Qwen3.8-27B (hosted) |
|---|---|---|
| Pages labelled with the right document type | 8/8 | 8/8 |
| Right page in the top 4 results | 18/19 | 18/19 |
| Correct answers | **18/21** | **20/21** |
| Refused the 2 questions it couldn't answer | ✅ | ✅ |

What surprised me:
- **Mistral struggled with "no" answers.** It had the right page but missed sentences like *"Not suitable for autoclave sterilization."* The bigger model got them.
- **The last wrong answer is a search problem, not a model problem.** "When was the lot manufactured?" pulled up the wrong page in both runs. Adding keyword search (BM25) next to vector search is my next fix.
- **A feature I was proud of didn't help.** Letting the LLM pick which document type to search gave the same accuracy and made it about 50% slower, so I turned it off by default.
- **Fixing the LLM sometimes meant not using it.** It kept mislabelling the cover letter because the letter *mentions* the certificate. A simple rule ("starts with *To Whom It May Concern*, ends with *Sincerely*") fixed what prompt changes couldn't.

These numbers come from one 8-page sample and questions I wrote myself, so they're for comparing versions of this project, not a general accuracy claim.

## From notebook to project

My first version was a Colab notebook. When I rebuilt it as a proper package with tests, I found bugs I hadn't noticed: every page was classified twice, the chunks were longer than the embedding model can read (so most of each chunk was ignored), and the "relevance %" always showed 100% for the top result no matter what.

## Run it yourself

```bash
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
copy .env.example .env           # pick Ollama (local) or a hosted API
ollama pull mistral
python app.py                    # http://localhost:7860
pytest -q
```
For scanned PDFs, also install Tesseract (Windows: `winget install -e --id UB-Mannheim.TesseractOCR`, Mac: `brew install tesseract`). Without it, the app still works on normal PDFs.

The sample PDFs (`data/sample/`, a normal one and a scanned copy) are made up by `scripts/make_sample_pdf.py`. No real company or Pfizer documents are in this repo.

---
Utsav Shrestha · CS (Data Science), Jacksonville State University · [LinkedIn](https://www.linkedin.com/in/ushrestha8) · [GitHub](https://github.com/ushrestha8)
