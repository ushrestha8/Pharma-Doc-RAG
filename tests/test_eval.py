import json
import sys

from conftest import ROOT
from test_retriever import FakeEmbedder
from test_pipeline import RecordingLLM

sys.path.insert(0, str(ROOT / "eval"))
from run_eval import evaluate  # noqa: E402

from pharmarag.pipeline import RAGPipeline


def test_eval_runs_and_reports_all_metrics():
    spec = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    result = evaluate(RAGPipeline(llm=RecordingLLM(), embedder=FakeEmbedder()), spec, verbose=False)
    assert result["page_classification"].endswith("/8")
    assert result["retrieval_hit@4"].endswith("/19")
    assert result["answer_accuracy"].endswith("/21")
    # The fake model always says the lot number, so exactly that question passes.
    assert [r["q"] for r in result["rows"] if r["correct"]] == ["What is the lot number?"]


def test_grading_rules():
    from run_eval import is_correct
    lot = {"pages": [2], "must_include": ["NW2405-117"]}
    assert is_correct("The lot is NW2405-117 [1].", lot)
    assert not is_correct("I couldn't find that in the document.", lot)
    autoclave = {"pages": [6], "any_of": ["not suitable", "cannot"]}
    assert is_correct("It is not suitable for autoclave sterilization [2].", autoclave)
    assert not is_correct("I couldn't find that. It does not mention autoclaving.", autoclave)
    ceo = {"pages": [], "must_include": []}
    assert is_correct("I couldn\u2019t find that in the document.", ceo)
    assert not is_correct("The CEO is Dana Rivera.", ceo)
