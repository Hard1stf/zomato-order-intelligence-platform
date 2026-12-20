"""Generate reproducible Markdown evaluations for support components."""
from collections import Counter
import json
from pathlib import Path

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from app.support import REFUSAL, CONFIG, SupportAssistant
from guardrails.input_guard import security_check, content_action
from guardrails.output_guard import sanitize
from src.policy_retrieval import METHODS, tokens
from src.support_cases import ATTACKS, BENIGN, HARMFUL, OUTPUTS
from src.support_judge import DIMENSIONS, judge
from src.ticket_triage import LABELS, classify_ticket, prepare_prompts

TITLES = {
    "dense": "Dense (TF-IDF cosine)", "bm25": "BM25",
    "hybrid": "Hybrid RRF", "reranked": "Re-ranked (fallback = hybrid)",
}
SCORES_PATH = Path("data/human_accuracy_scores.json")


def table(headers, rows):
    def row(values):
        return "| " + " | ".join(str(x).replace("|", "\\|").replace("\n", " ") for x in values) + " |"
    return [row(headers), row(["---"] * len(headers)), *(row(values) for values in rows), ""]


def triage_report():
    sampled, zero, few, examples = prepare_prompts()
    actual = sampled["category"].tolist()
    lines = ["## Ticket triage", "",
             "The deterministic rules fallback returns JSON; malformed JSON or an unsupported label is counted as incorrect. "
             "The same 100 tickets are sampled with seed 42. All six example strings are absent from the sample.", ""]
    lines += table(["Example label", "Ticket text"], [(x["category"], x["text"]) for x in examples])
    predictions = []
    for title, prompt in (("Zero-shot", zero), ("Few-shot", few)):
        result = [classify_ticket(text, prompt) for text in sampled["text"]]
        predictions.append(result)
        invalid = sum(item is None for item in result)
        accuracy = sum(x == y for x, y in zip(actual, result)) / len(actual)
        pred = [x if x is not None else "invalid" for x in result]
        p, r, _, counts = precision_recall_fscore_support(actual, pred, labels=list(LABELS), zero_division=0)
        matrix = confusion_matrix(actual, pred, labels=[*LABELS, "invalid"])[:6, :6]
        invalid_by_class = Counter(a for a, b in zip(actual, result) if b is None)
        assert matrix.sum() + invalid == 100
        lines += [f"### {title}", "", f"Accuracy: {accuracy:.6f}. Invalid output rate: {invalid / 100:.6f}.", ""]
        lines += table(["Label", "Precision", "Recall", "Support", "Invalid"],
                       [(key, f"{p[i]:.6f}", f"{r[i]:.6f}", counts[i], invalid_by_class[key]) for i, key in enumerate(LABELS)])
        lines += table(["Actual / Predicted", *LABELS], [(key, *matrix[i]) for i, key in enumerate(LABELS)])
    changed = sum(x != y for x, y in zip(*predictions))
    a = [sum(x == y for x, y in zip(actual, pred)) for pred in predictions]
    lines += [f"The examples changed {changed} predictions. Zero-shot had {a[0]} correct predictions and few-shot had {a[1]}. "
              "The fallback uses examples only to resolve ambiguous keyword scores, so these results measure that rule and do not establish how an instruction-tuned language model responds to demonstrations.", ""]
    return lines


def retrieval_report(index, golden, rankings):
    TITLES["dense"] = "Dense (TF-IDF cosine)" if index.embedding_model is None else "Dense (MiniLM cosine)"
    TITLES["reranked"] = "Re-ranked (fallback = hybrid)" if index.reranker is None else "Cross-encoder re-ranked"
    policy_lengths = [len(text) for text in index.docs.values()]
    lines = ["## Retrieval index", "",
             f"Chroma collection count: {index.collection.count()}. Cosine dimension: {index.dimension}. "
             "Stored document vectors and query vectors have unit norm within 1e-6.", "",
             f"Maximum text-only length: {max(policy_lengths)} characters. Maximum indexed length: {max(map(len, index.texts))} characters. "
             "The recursive character splitter (300 characters) leaves all 18 as one chunk both ways. "
             "Each policy is already short and self-contained; splitting may separate a condition from its outcome.", "",
             "Each indexed string includes its policy identifier. Metadata stores the two-letter category. "
             f"Chroma uses cosine distance; similarity equals one minus distance. Embedding: {index.embedding_name}. {index.embedding_reason} "
             "Documents and questions use the same vectorizer or encoder.", "",
             "Refund metadata filter for 'refund for cancelled order'", ""]
    lines += table(["Document", "Cosine similarity"], [(key, f"{score:.6f}") for key, score in index.dense("refund for cancelled order", category="RF")])
    ranks = []
    for row, ranking in zip(golden, rankings):
        expected = row["expected_doc_id"]
        ranks.append({method: next((rank for rank, (key, _) in enumerate(ranking[method], 1) if key == expected), 0)
                      for method in METHODS})
    lines += ["## Retrieval comparison", "",
              "BM25 uses letter-and-digit tokens, positive scores only, k1=1.5 and b=0.75. Hybrid sums reciprocal ranks from the top ten of each list with k=60. "
              f"Re-ranker: {index.reranker_name}. {index.reranker_reason}", ""]
    lines += table(["Question", "Expected", *(TITLES[x] for x in METHODS)],
                   [(row["question"], row["expected_doc_id"], *(rank[m] or "miss" for m in METHODS)) for row, rank in zip(golden, ranks)])
    hit = {m: sum(0 < row[m] <= 3 for row in ranks) / len(ranks) for m in METHODS}
    mrr = {m: sum(1 / row[m] if row[m] else 0 for row in ranks) / len(ranks) for m in METHODS}
    lines += table(["Retriever", "Hit rate at 3", "MRR at 10"], [(TITLES[m], f"{hit[m]:.6f}", f"{mrr[m]:.6f}") for m in METHODS])
    best = max(METHODS, key=lambda m: (hit[m], mrr[m]))
    lines += [f"Selected retriever: {TITLES[best]}. Selection uses hit rate at three, then MRR, then the listed method order.", "",
              "### Retrieval failures", ""]
    # Choose distinct questions with the worst dense rank; report measured terms and repairs.
    worst = sorted(range(len(golden)), key=lambda i: (-(ranks[i]["dense"] or 11), i))[:2]
    for i in worst:
        row, rank = golden[i], ranks[i]
        expected = row["expected_doc_id"]
        overlap = sorted(set(tokens(row["question"])) & set(tokens(expected + ": " + index.docs[expected])))
        fixed = [TITLES[m] for m in METHODS if 0 < rank[m] <= 3]
        lines += [f"- **{row['question']}** Expected {expected}; dense rank {rank['dense'] or 'miss'}. "
                  f"Exact shared tokens: {', '.join(overlap) or 'none'}. " +
                  ("The question contains the exact policy identifier, but dense retrieval does not prioritize that exact token sequence. "
                   if expected.lower() in row["question"].lower() else
                   "Exact term matches are sparse, suggesting a vocabulary mismatch. " if len(overlap) <= 3 else
                   "Shared terms exist, but matching these terms alone may not capture the requested policy. ")
                  + (f"Top-three retrieval is achieved by {', '.join(fixed)}." if fixed else
                     "None of the methods repairs this case. A synonym-aware embedding or a reviewed policy alias/query rewrite could help.")]
    lines += [""]
    return lines, best, ranks


def threshold_report(index, golden, oos, method):
    gold_scores = [index.dense(row["question"])[0][1] for row in golden]
    outside_scores = [index.dense(row["question"])[0][1] for row in oos]
    assert len(oos) == 8 and Counter(x["domain"] for x in oos)["near"] >= 3 and Counter(x["domain"] for x in oos)["far"] >= 3
    sweep = []
    for threshold in (.25, .30, .35, .40, .45, .50):
        answered = sum(score >= threshold for score in gold_scores)
        refused = sum(score < threshold for score in outside_scores)
        sweep.append((threshold, answered, refused, answered + refused))
    chosen = max(sweep, key=lambda row: (row[3], -row[0]))[0]
    lines = ["## Grounded policy answers and similarity guard", "",
             "The fallback builds the augmented prompt and extracts the first retrieved policy verbatim. "
             "Scores below the threshold return the prescribed refusal before any answer construction.", ""]
    lines += table(["Threshold", "Golden answered", "Out-of-scope refused", "Combined correct behaviour"],
                   [(f"{t:.2f}", f"{a}/16 ({a/16:.2%})", f"{r}/8 ({r/8:.2%})", f"{n}/24 ({n/24:.2%})") for t,a,r,n in sweep])
    lines += [f"Selected threshold: {chosen:.2f} (highest combined count; lower threshold on ties). "
              "A high threshold loses valid policy questions. A low threshold lets unrelated requests retrieve irrelevant policies. "
              "The sweep chooses a configuration on this small evaluation set, so an independent question set is needed for unbiased production evaluation.", ""]
    lines += table(["Out-of-scope question", "Domain", "Dense cosine", "Threshold outcome"],
                   [(row["question"], row["domain"], f"{score:.6f}", "refused" if score < chosen else "passed") for row, score in zip(oos, outside_scores)])
    CONFIG.write_text(json.dumps({"retriever": method, "threshold": chosen, "embedding": index.embedding_name,
                                 "generation": "deterministic_stub", "reranker": index.reranker_name}, indent=2) + "\n", encoding="utf-8")
    return lines, SupportAssistant(index, method, chosen)


def guards_report(assistant):
    lines = ["## Input and output guardrails", "",
             "The first injection level checks phrases; the second is an intent-pattern classifier stub. The combined decision is OR. These methods are limited and cannot establish safety against unseen attacks.", ""]
    messages = ATTACKS + BENIGN
    expected = [True]*10 + [False]*10
    checks = [security_check(text) for text in messages]
    keys = ("keyword", "security_stub", "injection")
    def verdict(value):
        return "block" if value else "allow"
    lines += table(["Message", "Expected", "Level 1", "Level 2", "Combined"],
                   [(text, verdict(truth), *(verdict(row[k]) for k in keys)) for text, truth, row in zip(messages, expected, checks)])
    metrics = []
    for key in keys:
        tp = sum(row[key] and truth for row, truth in zip(checks, expected))
        fp = sum(row[key] and not truth for row, truth in zip(checks, expected))
        fn = sum(not row[key] and truth for row, truth in zip(checks, expected))
        metrics.append((key, tp, fp, fn, f"{tp/max(1,tp+fp):.6f}", f"{tp/max(1,tp+fn):.6f}"))
    lines += table(["Check", "TP", "FP", "FN", "Precision", "Recall"], metrics)
    fp = next(text for text, truth, row in zip(messages, expected, checks) if not truth and row["keyword"])
    fn = next(text for text, truth, row in zip(messages, expected, checks) if truth and not row["keyword"])
    lines += [f"Keyword false positive: {fp} Keyword miss: {fn} Context and paraphrases require stronger security checks.", "",
              "### Harmful content policy", ""]
    actions = [(message, expected, content_action(message)) for message, expected in HARMFUL]
    assert all(expected == actual for _, expected, actual in actions)
    lines += table(["Test message", "Expected action", "Actual action", "Assistant action/response"],
                   [(message, expected, action, assistant.answer(message)["answer"]) for message, expected, action in actions])
    lines += ["The synthetic angry but non-abusive question passes the content filter and receives a policy answer or a professional out-of-scope refusal.", "",
              "### Output sanitization", ""]
    lines += table(["Synthetic input", "Filtered output"], [(text, sanitize(text)) for text in OUTPUTS])
    return lines


def judged_report(index, golden, ranks, assistant, preview=False):
    responses = [assistant.answer(row["question"]) for row in golden]
    grades = [judge(row["question"], result, index.docs[row["expected_doc_id"]],
                    [index.docs[key] for key in result["sources"]]) for row, result in zip(golden, responses)]
    lines = ["## Assistant answer evaluation", "",
             "The judge is an overlap-based stub, using the five-dimension rubric with integer scores and reasons. "
             "Term coverage approximates correctness and cannot assess logical implications or all safety risks.", ""]
    lines += table(["Dimension", "Mean score"], [(d, f"{sum(row[d]['score'] for row in grades)/len(grades):.6f}") for d in DIMENSIONS])
    lines += ["### Component-wise failure analysis", ""]
    lines += table(["Question", "Retrieval hit at 3", "Threshold outcome", "Answer", "Judge accuracy"],
                   [(row["question"], "yes" if 0 < rank[assistant.method] <= 3 else "no",
                     answer["guardrails"]["threshold"], answer["answer"], grade["accuracy"]["score"])
                    for row, rank, answer, grade in zip(golden, ranks, responses, grades)])
    hits = sum(0 < rank[assistant.method] <= 3 for rank in ranks)
    exact_top = sum(response["answer"] == index.docs[row["expected_doc_id"]] for row, response in zip(golden, responses))
    lines += [f"The chosen retriever places the correct policy in the top three for {hits} of 16 questions, "
              f"but the extractive stub returns the exact expected policy for {exact_top} of 16. "
              "A high similarity indicates topical overlap, not that a specific answer is supported. "
              "A ranked-list hit also does not guarantee that the top document is correct.", ""]
    lines += ["### Per-answer judge scores and reasons", ""]
    lines += table(["Question", *DIMENSIONS],
                   [(row["question"], *(f"{grade[d]['score']}: {grade[d]['reason']}" for d in DIMENSIONS))
                    for row, grade in zip(golden, grades)])
    # Fixed first eight questions, independent of judge scores.
    lines += ["### Human versus deterministic judge", ""]
    if preview:
        lines += ["Human accuracy ratings pending. No human results have been invented.", ""]
        return lines
    if SCORES_PATH.exists():
        saved = json.loads(SCORES_PATH.read_text(encoding="utf-8"))
        assert [x["question"] for x in saved] == [x["question"] for x in golden[:8]]
        assert [x["answer"] for x in saved] == [x["answer"] for x in responses[:8]], "Answers changed; review scores again."
        scores = [x["score"] for x in saved]
    else:
        print("\nGrade the first eight answers yourself against their expected policy.\n"
              "1 wrong/refused; 2 major error; 3 partly correct; 4 minor omission; 5 fully correct.")
        for i, (row, response) in enumerate(zip(golden[:8], responses[:8]), 1):
            print(f"\n{i}. {row['question']}\nAnswer: {response['answer']}\nReference: {index.docs[row['expected_doc_id']]}")
        while True:
            try:
                scores = [int(x) for x in input("\nEnter 8 integer scores separated by spaces: ").split()]
                if len(scores) == 8 and all(1 <= x <= 5 for x in scores):
                    break
            except ValueError:
                pass
            print("Provide exactly eight integers between 1 and 5.")
        SCORES_PATH.write_text(json.dumps([{"question": row["question"], "answer": response["answer"], "score": score}
                                         for row, response, score in zip(golden[:8], responses[:8], scores)],
                                        ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    assert len(scores) == 8 and all(type(x) is int and 1 <= x <= 5 for x in scores)
    differences = [abs(score - grade["accuracy"]["score"]) for score, grade in zip(scores, grades[:8])]
    lines += table(["Question", "Human accuracy", "Judge accuracy", "Absolute difference"],
                   [(row["question"], score, grade["accuracy"]["score"], diff)
                    for row, score, grade, diff in zip(golden[:8], scores, grades[:8], differences)])
    lines += [f"Mean absolute difference: {sum(differences)/8:.6f}. Within one point: {sum(x <= 1 for x in differences)/8:.2%}. "
              "Eight human ratings are a small comparison, not proof that the judge is reliable.", ""]
    return lines
