"""Evaluate ticket triage, retrieval, guards and the support assistant."""

import argparse
import json
from pathlib import Path

from src.policy_retrieval import PolicyIndex
from src.support_eval import triage_report, retrieval_report, threshold_report, guards_report, judged_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Independent test without claiming human scores")
    args = parser.parse_args()
    index = PolicyIndex()
    golden = json.loads(Path("data/golden_set.json").read_text(encoding="utf-8"))
    oos = json.loads(Path("data/oos_questions.json").read_text(encoding="utf-8"))
    assert len(golden) == 16
    lines = ["# Part D: Support Assistant", "",
             "Free local CPU path: deterministic JSON classifier, extractive answer stub and deterministic judge. "
             f"ChromaDB embedding: {index.embedding_name}; re-ranker: {index.reranker_name}. "
             "The generation stub avoids a large language model in the constrained CPU workflow (no LLM benchmark is claimed).", ""]
    lines += triage_report()
    ranks = [index.rankings(row["question"]) for row in golden]
    retrieval, method, rank_rows = retrieval_report(index, golden, ranks)
    lines += retrieval
    threshold, assistant = threshold_report(index, golden, oos, method)
    lines += threshold
    lines += guards_report(assistant)
    lines += judged_report(index, golden, rank_rows, assistant, args.preview)
    report = "\n".join(lines)
    path = Path("reports/partD_support_assistant.md")
    path.parent.mkdir(exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(report)
    if args.preview:
        print("Support assistant preview passed; human scoring pending.")
    else:
        print("Support assistant checks passed. Report written to reports/partD_support_assistant.md")


if __name__ == "__main__":
    main()
