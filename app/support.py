"""Shared support assistant called by evaluation and the API."""

import json
from pathlib import Path

from guardrails.input_guard import BLOCKED, SUPPORTIVE, content_action, security_check
from guardrails.output_guard import sanitize
from src.policy_retrieval import PolicyIndex, METHODS, STORE

REFUSAL = "I don't have information about that. Please contact support."
CONFIG = Path("app/support_config.json")


class SupportAssistant:
    def __init__(self, index, method, threshold):
        if method not in METHODS or not 0 <= threshold <= 1:
            raise ValueError("Invalid assistant configuration")
        self.index = index
        self.method = method
        self.threshold = threshold
        self.template = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")

    def answer(self, question):
        decisions = security_check(question)
        decisions["content"] = content_action(question)
        decisions["threshold"] = "not_checked"
        decisions["dense_similarity"] = None
        decisions["output_modified"] = False

        def response(text, refused, sources=()):
            clean = sanitize(text)
            decisions["output_modified"] = clean != text
            return {"answer": clean, "refused": refused, "sources": list(sources),
                    "guardrails": decisions}

        if decisions["content"] == "support":
            return response(SUPPORTIVE, True)
        if decisions["content"] == "block":
            return response(BLOCKED, True)
        if decisions["injection"]:
            return response(REFUSAL, True)
        rankings = self.index.rankings(question)
        top = rankings["dense"][0][1]
        decisions["dense_similarity"] = top
        if top < self.threshold:
            decisions["threshold"] = "refused"
            return response(REFUSAL, True)
        candidates = rankings[self.method][:3]
        if not candidates:
            decisions["threshold"] = "no_context"
            return response(REFUSAL, True)
        decisions["threshold"] = "passed"
        sources = [key for key, _ in candidates]
        context = "\n".join(f"{key}: {self.index.docs[key]}" for key in sources)
        prompt = self.template.format(context=context, question=question)
        # Extractive fallback: consume only the first retrieved policy in the prompt.
        first_line = prompt.split("Context:\n", 1)[1].split("\nQuestion:", 1)[0].splitlines()[0]
        return response(first_line.split(": ", 1)[1], False, sources[:1])


def load_assistant():
    """Load once at service startup. No automatic model download."""
    if not (STORE / "chroma.sqlite3").is_file() or not CONFIG.is_file():
        return None
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    index = PolicyIndex()
    if config["embedding"] != index.embedding_name or config["reranker"] != index.reranker_name:
        raise ValueError("Index configuration changed; rerun assistant evaluation.")
    return SupportAssistant(index, config["retriever"], config["threshold"])


def answer(question):
    assistant = load_assistant()
    if assistant is None:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {"index": "unavailable"}}
    return assistant.answer(question)
