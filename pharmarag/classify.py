from typing import List
from .models import DOC_TYPES, LogicalDocument, Page

CLASSIFY_PROMPT = """You are a pharmaceutical document classifier. Classify the page below
into ONE of these document types:

- Cover Letter: a formal letter (often "To Whom It May Concern") about a product or storage.
- Certificate Of Quality: lot numbers, manufacture/expiration dates, test results.
- Packaging Specification: packaging components, materials, part numbers, change history.
- Bse/Tse Declaration: declaration about animal-origin materials and TSE compliance.
- Material Description: materials of construction, sterilization compatibility.
- Supplier Qualification: supplier audits, ISO 9001 / ISO 13485 certificates, approved products.
- Chain Of Custody: manufactured assemblies, traceability, manufacturing-to-shipment flow.
- Other: ONLY if none of the above fit.

Page content:
{text}

Classify by what this page IS (its format and purpose), not by other documents it mentions.
A letter that refers to a certificate is still a Cover Letter.

Respond with ONLY the document type name."""

# Backup plan when no LLM is available (or it fails): look for telltale words.
KEYWORDS = {
    "Cover Letter": ["to whom it may concern", "sincerely", "dear "],
    "Certificate Of Quality": ["certificate of quality", "certificate of analysis", "expiration date"],
    "Packaging Specification": ["packaging specification", "carton", "secondary packaging"],
    "Bse/Tse Declaration": ["bse", "tse", "spongiform", "animal origin"],
    "Material Description": ["materials of construction", "material description"],
    "Supplier Qualification": ["supplier qualification", "iso 13485", "audit"],
    "Chain Of Custody": ["chain of custody", "traceab", "shipped"],
}


def clean_label(raw: str) -> str:
    """Map whatever the model said onto one of DOC_TYPES."""
    text = raw.strip().lower().replace("*", "").replace('"', "").replace("`", "")
    for label in DOC_TYPES:
        if label.lower() in text:
            return label
    return "Other"


def classify_by_keywords(text: str) -> str:
    lower = text.lower()
    scores = {label: sum(word in lower for word in words) for label, words in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "Other"


def obvious_type(text: str):
    """Cheap, high-precision rules for pages whose format gives them away."""
    lower = text.lower()
    if ("to whom it may concern" in lower or "dear " in lower) and "sincerely" in lower:
        return "Cover Letter"
    return None


def classify_page(text: str, llm=None, max_chars: int = 1500) -> str:
    rule = obvious_type(text)
    if rule:
        return rule
    if llm is None:
        return classify_by_keywords(text)
    try:
        return clean_label(llm.chat(CLASSIFY_PROMPT.format(text=text[:max_chars]), max_tokens=20))
    except Exception as exc:
        print(f"LLM classification failed, using keywords instead: {exc}")
        return classify_by_keywords(text)


def segment(pages: List[Page], llm=None) -> List[LogicalDocument]:
    """Classify each page ONCE, then group consecutive same-type pages into documents."""
    docs: List[LogicalDocument] = []
    for page in pages:
        page.doc_type = classify_page(page.text, llm)
        if docs and docs[-1].doc_type == page.doc_type:
            docs[-1].pages.append(page)
        else:
            docs.append(LogicalDocument(f"doc_{len(docs)}", page.doc_type, [page]))
    return docs