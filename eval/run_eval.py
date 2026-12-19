"""Measure the pipeline on eval/questions.json.

Three numbers, each answering a different question:
  1. Page classification accuracy: did we label each page with the right document type?
  2. Retrieval hit rate @1 and @k: was a correct page in the top 1 / top k passages?
  3. Answer accuracy: does the answer contain the expected facts (or refuse when it should)?

Usage:
  python eval/run_eval.py                 # uses the model in .env
  python eval/run_eval.py --no-route      # turn off LLM routing to compare
  python eval/run_eval.py --model mistral-rag --label "Mistral-7B local"
"""
import argparse
import re
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pharmarag.llm import LLM  # noqa: E402
from pharmarag.pipeline import RAGPipeline  # noqa: E402


REFUSAL = "couldn't find"


def is_correct(answer_text: str, item: dict) -> bool:
    """Simple, transparent grading by expected keywords.

    must_include: every phrase must appear.  any_of: at least one must appear.
    Answerable questions also fail if the model refused ("couldn't find").
    """
    text = answer_text.lower().replace("\u2019", "'")
    if not item["pages"]:  # unanswerable: the only right answer is a refusal
        return REFUSAL in text
    if REFUSAL in text:
        return False
    must = all(w.lower() in text for w in item.get("must_include", []))
    any_ok = not item.get("any_of") or any(w.lower() in text for w in item["any_of"])
    return must and any_ok


def evaluate(rag: RAGPipeline, spec: dict, k: int = 4, auto_route: bool = True, verbose=True) -> dict:
    rag.load_pdf(ROOT / spec["pdf"])

    # 1. Page classification
    truth = {int(p): t for p, t in spec["page_types"].items()}
    predicted = {page.page_num: doc.doc_type for doc in rag.docs for page in doc.pages}
    pages_right = sum(predicted.get(p) == t for p, t in truth.items())

    # 2 + 3. Retrieval and answers
    hit1 = hitk = answer_right = answerable = 0
    rows = []
    for item in spec["questions"]:
        answer = rag.ask(item["q"], k=k, auto_route=auto_route)
        correct = is_correct(answer.text, item)
        answer_right += correct

        hit_1 = hit_k = None
        if item["pages"]:  # unanswerable questions have no correct page
            answerable += 1
            spans = [range(c.page_start, c.page_end + 1) for c, _ in answer.sources]
            found = [any(p in span for p in item["pages"]) for span in spans]
            hit_1, hit_k = bool(found[:1] and found[0]), any(found)
            hit1 += hit_1
            hitk += hit_k
        rows.append({"q": item["q"], "answer": answer.text, "correct": correct,
                     "hit@1": hit_1, f"hit@{k}": hit_k, "searched": answer.routed_to or "all"})
        if verbose:
            print(f"{'PASS' if correct else 'FAIL'}  {item['q']}")

    n = len(spec["questions"])
    return {
        "page_classification": f"{pages_right}/{len(truth)}",
        "retrieval_hit@1": f"{hit1}/{answerable}",
        f"retrieval_hit@{k}": f"{hitk}/{answerable}",
        "answer_accuracy": f"{answer_right}/{n}",
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="override LLM_MODEL from .env")
    parser.add_argument("--label", default=None, help="name for this run in the results file")
    parser.add_argument("--no-route", action="store_true", help="disable LLM query routing")
    parser.add_argument("-k", type=int, default=4)
    parser.add_argument("--pdf", help="evaluate a different copy of the packet, e.g. the scanned one")
    args = parser.parse_args()

    spec = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    if args.pdf:
        spec["pdf"] = args.pdf
    llm = LLM(model=args.model)
    try:  # fail fast if the model name, key or server is wrong
        llm.chat("Reply with the word OK.", max_tokens=5)
    except Exception as exc:
        sys.exit(f"Could not reach model '{llm.model}': {exc}")
    start = time.perf_counter()
    result = evaluate(RAGPipeline(llm=llm), spec, k=args.k, auto_route=not args.no_route)
    result["seconds"] = round(time.perf_counter() - start, 1)
    result["model"] = args.label or llm.model
    result["routing"] = not args.no_route
    result["pdf"] = spec["pdf"]

    print("\n=== Results ===")
    for key, value in result.items():
        if key != "rows":
            print(f"{key:>22}: {value}")

    out = ROOT / "eval" / "results"
    out.mkdir(exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9._-]", "_", f"{result['model']}{'' if result['routing'] else '_noroute'}{'_scanned' if 'scanned' in spec['pdf'] else ''}")
    (out / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved details to eval/results/{name}.json")


if __name__ == "__main__":
    main()
