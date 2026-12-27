"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Start by running the all-Haiku configuration (python bench.py --config haiku) and reading, per category,
    where Haiku fails. Then write rules that send those questions to Sonnet. Look at the questions themselves
    (evals/tasks.jsonl): what do the hard ones have in common?"""
    if len(split_parts(question)) > 1:      # Haiku answers only one part of a multi-part question
        return SONNET
    # Whole words (\b), so that "בין" does not match inside "מבין", nor "עולה" inside "פעולה".
    if re.search(r"\b(בין|לעומת|מול|בהשוואה|הבדל|ההבדל|שונה)ו?ה?\b", question):   # Haiku may drop one of the subjects
        return SONNET
    if re.search(r"\b(מחיר|המחיר|עולה|עולים|עלות|העלות|דמי)ו?ה?\b", question):    # Haiku may quote an old price list
        return SONNET
    return HAIKU


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    question, report = result["question"], result["report"]
    if not result["citations"] and GAP not in report:       # no source, and no admission that none was found
        return True, "no citations"
    for citation in result["citations"]:
        doc_id = citation["doc_id"]
        if doc_id not in result["fetched"]:                 # also catches a made-up doc_id
            return True, f"cited but never fetched: {doc_id}"
        doc = corpus().docs[doc_id]
        # an old document is fine when the question asks about its year ("מדיניות 2023")
        asked = any(year in question for year in re.findall(r"20\d\d", doc.title + doc.id))
        if doc.status == "superseded" and not asked:
            return True, f"cited a superseded document: {doc_id}"
    parts = len(split_parts(question))
    claims = len(re.findall(r"\[\d+\]", report.partition("מקורות:")[0]))
    if parts > 1 and claims < parts:                        # at least one part was left without an answer
        return True, f"{claims} claims for {parts} parts"
    return False, ""
