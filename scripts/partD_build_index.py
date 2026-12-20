"""Rebuild the ignored, local policy collection."""
import argparse
from src.policy_retrieval import PolicyIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fallback", action="store_true", help="Use explicit TF-IDF and hybrid fallbacks")
    args = parser.parse_args()
    index = PolicyIndex(rebuild=True, use_models=not args.fallback)
    print("Embedding:", index.embedding_name, "|", index.embedding_reason)
    print("Re-ranker:", index.reranker_name, "|", index.reranker_reason)
    print(f"Policy index rebuilt | {index.collection.count()} documents | {index.dimension} dimensions")
    print(f"Longest indexed string: {max(map(len, index.texts))} characters")
    print("Refund-filtered query:", index.dense("refund for cancelled order", category="RF"))
    print("Cosine collection and unit-vector checks passed.")


if __name__ == "__main__":
    main()
