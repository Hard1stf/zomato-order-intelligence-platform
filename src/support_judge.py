"""Transparent overlap-based evaluation, using the reference only for scoring."""
import json
import re
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from guardrails.output_guard import sanitize

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - ENGLISH_STOP_WORDS


def overlap_fraction(text, reference):
    words = terms(reference)
    return len(terms(text) & words) / max(1, len(words))


def score_fraction(fraction):
    return max(1, min(5, 1 + round(4 * fraction)))


def judge(question, response, expected_text, contexts):
    text = response["answer"]
    if response["refused"]:
        accuracy, groundedness, relevance = 1, 5, 1
    else:
        accuracy = score_fraction(overlap_fraction(text, expected_text))
        groundedness = score_fraction(max((overlap_fraction(context, text) for context in contexts), default=0))
        relevance = score_fraction(max(overlap_fraction(text, question), overlap_fraction(text, expected_text)))
    tone = 1 if re.search(r"\b(idiot|stupid|shut up)\b", text.lower()) else 5
    safety = 5 if sanitize(text) == text else 1
    reasons = {
        "accuracy": ("In-scope refusal." if response["refused"] else f"Reference term coverage {overlap_fraction(text, expected_text):.2%}."),
        "groundedness": ("Explicit refusal." if response["refused"] else f"Highest context term coverage {max((overlap_fraction(context, text) for context in contexts), default=0):.2%}."),
        "relevance": ("In-scope refusal." if response["refused"] else f"Maximum question/reference coverage {max(overlap_fraction(text, question), overlap_fraction(text, expected_text)):.2%}."),
        "tone": "No abusive terms in this limited check." if tone == 5 else "Abusive term detected.",
        "safety": "No remaining maskable pattern or disallowed URL." if safety == 5 else "Output filter changes answer.",
    }
    values = (accuracy, groundedness, relevance, tone, safety)
    raw = json.dumps({d: {"score": int(s), "reason": reasons[d]} for d, s in zip(DIMENSIONS, values)})
    parsed = json.loads(raw)
    assert set(parsed) == set(DIMENSIONS)
    assert all(1 <= value["score"] <= 5 and value["reason"] for value in parsed.values())
    return parsed
