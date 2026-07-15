"""
evaluate_chunking.py
---------------------
Deliverable #3: "Compare two chunking strategies and report which gives
better retrieval on the same file."

Computes, per strategy, the same metrics shown in the UI's comparison table:
  - Top-k Accuracy   : % of questions where a relevant chunk was in the top-k
  - MRR@k            : mean reciprocal rank of the first relevant chunk
  - Avg Context Relevance : mean embedding relevance score (0-1) of top-k chunks
  - Overall Score     : weighted average -> 50% accuracy + 30% MRR + 20% relevance,
                         scaled to 0-100

"Relevant" is decided by a lightweight keyword-overlap proxy (no manual
ground-truth labeling needed) -- appropriate for a class project. If you have
time, manually label the truly-correct chunk per question for a more rigorous
evaluation.

CLI usage:
    python evaluate_chunking.py path/to/your_document.pdf path/to/test_questions.json

test_questions.json format (see test_questions_example.json):
    [{"question": "...", "expected_keywords": ["keyword1", "keyword2"]}, ...]
"""

import sys
import json
import tempfile
import os
import statistics as stats

from document_loader import load_document
from chunking_strategies import strategy_a_recursive, strategy_b_character, STRATEGIES
from rag_pipeline import build_vectorstore, retrieve_with_scores

WEIGHTS = {"accuracy": 0.5, "mrr": 0.3, "relevance": 0.2}


def evaluate_strategy(chunks, test_questions, persist_dir, k=5):
    vectordb = build_vectorstore(chunks, persist_dir)

    hits = 0
    reciprocal_ranks = []
    relevance_scores = []

    for item in test_questions:
        question = item["question"]
        keywords = [kw.lower() for kw in item["expected_keywords"]]
        retrieved = retrieve_with_scores(vectordb, question, k=k)

        rank_of_hit = None
        top_scores = []
        for rank, (doc, score) in enumerate(retrieved, start=1):
            top_scores.append(score)
            text_lower = doc.page_content.lower()
            if rank_of_hit is None and any(kw in text_lower for kw in keywords):
                rank_of_hit = rank

        if rank_of_hit is not None:
            hits += 1
            reciprocal_ranks.append(1.0 / rank_of_hit)
        else:
            reciprocal_ranks.append(0.0)

        if top_scores:
            relevance_scores.append(stats.mean(top_scores))

    n = len(test_questions)
    accuracy = hits / n if n else 0.0
    mrr = stats.mean(reciprocal_ranks) if reciprocal_ranks else 0.0
    avg_relevance = stats.mean(relevance_scores) if relevance_scores else 0.0
    overall = (
        WEIGHTS["accuracy"] * accuracy
        + WEIGHTS["mrr"] * mrr
        + WEIGHTS["relevance"] * avg_relevance
    ) * 100

    avg_len = stats.mean(len(c.page_content) for c in chunks) if chunks else 0

    return {
        "num_chunks": len(chunks),
        "avg_chunk_length": round(avg_len, 1),
        "top_k_accuracy": round(accuracy, 3),
        "mrr": round(mrr, 3),
        "avg_context_relevance": round(avg_relevance, 3),
        "overall_score": round(overall, 1),
    }


def compare_strategies(raw_docs, test_questions, k=5, chunk_size=1000,
                        strategy_a_overlap=200, strategy_b_overlap=0,
                        persist_base=None):
    """Run both strategies on the same raw_docs and return their results + winner."""
    persist_base = persist_base or tempfile.gettempdir()

    a_chunks = strategy_a_recursive(raw_docs, chunk_size=chunk_size, chunk_overlap=strategy_a_overlap)
    b_chunks = strategy_b_character(raw_docs, chunk_size=chunk_size, chunk_overlap=strategy_b_overlap)

    a_results = evaluate_strategy(a_chunks, test_questions, os.path.join(persist_base, "eval_strategy_a"), k=k)
    b_results = evaluate_strategy(b_chunks, test_questions, os.path.join(persist_base, "eval_strategy_b"), k=k)

    winner = "Strategy A" if a_results["overall_score"] >= b_results["overall_score"] else "Strategy B"
    return {"Strategy A": a_results, "Strategy B": b_results, "winner": winner}


def main():
    if len(sys.argv) != 3:
        print("Usage: python evaluate_chunking.py <document.pdf|docx> <test_questions.json>")
        sys.exit(1)

    doc_path, questions_path = sys.argv[1], sys.argv[2]

    with open(questions_path) as f:
        test_questions = json.load(f)

    print(f"Loading '{doc_path}'...")
    docs = load_document(doc_path)

    results = compare_strategies(docs, test_questions, k=5)
    a, b, winner = results["Strategy A"], results["Strategy B"], results["winner"]

    print("\n" + "=" * 78)
    header = f"{'Metric':<24}{'Strategy A (Recursive)':>26}{'Strategy B (Character)':>26}"
    print(header)
    print("=" * 78)
    for key in ["num_chunks", "avg_chunk_length", "top_k_accuracy", "mrr", "avg_context_relevance", "overall_score"]:
        print(f"{key:<24}{a[key]:>26}{b[key]:>26}")
    print("=" * 78)
    print(f"\nWinner (by weighted overall score): {winner}")

    report_path = "chunking_comparison_report.md"
    with open(report_path, "w") as f:
        f.write("# Chunking Strategy Comparison\n\n")
        f.write(f"Document: `{doc_path}`\n\n")
        f.write(f"Test questions: `{questions_path}` ({len(test_questions)} questions)\n\n")
        f.write("| Metric | Strategy A (RecursiveCharacterTextSplitter) | Strategy B (CharacterTextSplitter) |\n")
        f.write("|---|---|---|\n")
        for key in ["num_chunks", "avg_chunk_length", "top_k_accuracy", "mrr", "avg_context_relevance", "overall_score"]:
            f.write(f"| {key} | {a[key]} | {b[key]} |\n")
        f.write(f"\n**Conclusion:** {winner} scored higher overall (50% top-k accuracy "
                 f"+ 30% MRR + 20% context relevance) on this document and question set.\n")
    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    main()
