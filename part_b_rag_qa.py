"""
Member 3 - Pipeline B execution script.

Loads the existing flattened QuAC evaluation subset, runs the Generative RAG
pipeline, and saves predictions for Member 4's independent evaluation.

Example:
    python part_b_rag_qa.py --input outputs/quac_eval_subset.json --limit 3
    python part_b_rag_qa.py --input outputs/quac_eval_subset.json
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from src.rag_pipeline import RAGPipeline


def load_examples(path):
    """Load flattened QuAC examples from a JSON list or common wrapper object."""
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        for key in ("examples", "data", "records"):
            if isinstance(data.get(key), list):
                return data[key]

    raise ValueError(
        "Expected the input JSON to contain a list of examples "
        "or a dictionary with an examples/data/records list."
    )


def main():
    parser = argparse.ArgumentParser(
        description="Run Pipeline B Generative RAG on the QuAC evaluation subset."
    )
    parser.add_argument(
        "--input",
        default="outputs/quac_eval_subset.json",
        help="Path to the flattened QuAC evaluation subset JSON.",
    )
    parser.add_argument(
        "--output",
        default="outputs/pipeline_b_predictions.json",
        help="Path for the generated predictions JSON.",
    )
    parser.add_argument(
        "--log",
        default="outputs/pipeline_b_execution_log.txt",
        help="Path for the execution log.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of examples to run (use 3 for the first smoke test).",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.log) or ".", exist_ok=True)

    examples = load_examples(args.input)
    if args.limit is not None:
        examples = examples[:args.limit]

    pipeline = RAGPipeline(top_k=args.top_k)
    predictions = []
    started = time.time()

    with open(args.log, "w", encoding="utf-8") as log_file:
        def log(message):
            print(message)
            log_file.write(message + "\n")
            log_file.flush()

        log("Pipeline B - Generative RAG execution")
        log(f"Started UTC: {datetime.now(timezone.utc).isoformat()}")
        log(f"Input file: {args.input}")
        log(f"Examples selected: {len(examples)}")
        log(f"Top-K retrieved chunks: {args.top_k}")
        log("-" * 60)

        for index, example in enumerate(examples, start=1):
            example_id = example.get("example_id", str(index))
            question = example.get("question", "")
            context = example.get("context", "")
            question_with_history = example.get("question_with_history") or question

            try:
                result = pipeline.answer_question(
                    question=question,
                    context=context,
                    question_with_history=question_with_history,
                )

                record = {
                    "example_id": example_id,
                    "dialogue_id": example.get("dialogue_id"),
                    "turn_index": example.get("turn_index"),
                    "question": question,
                    "question_with_history": question_with_history,
                    "context": context,
                    "reference_answers": example.get("answers", []),
                    "is_unanswerable": example.get("is_unanswerable"),
                    "generated_answer": result["answer"],
                    "retrieved_context": result["retrieved_context"],
                    "retrieval_scores": result["retrieval_scores"],
                    "predicted_unanswerable": result["is_unanswerable"],
                    "status": "success",
                }
                log(
                    f"[{index}/{len(examples)}] {example_id}: "
                    f"{result['answer'][:180]}"
                )

            except Exception as error:
                record = {
                    "example_id": example_id,
                    "dialogue_id": example.get("dialogue_id"),
                    "turn_index": example.get("turn_index"),
                    "question": question,
                    "question_with_history": question_with_history,
                    "context": context,
                    "reference_answers": example.get("answers", []),
                    "is_unanswerable": example.get("is_unanswerable"),
                    "generated_answer": None,
                    "retrieved_context": [],
                    "retrieval_scores": [],
                    "predicted_unanswerable": None,
                    "status": "error",
                    "error": str(error),
                }
                log(f"[{index}/{len(examples)}] {example_id}: ERROR - {error}")

            predictions.append(record)

            # Save after each example so progress is not lost if the runtime stops.
            with open(args.output, "w", encoding="utf-8") as output_file:
                json.dump(predictions, output_file, indent=2, ensure_ascii=False)

        elapsed = time.time() - started
        successful = sum(item["status"] == "success" for item in predictions)
        failed = len(predictions) - successful
        log("-" * 60)
        log(f"Completed in {elapsed:.1f} seconds")
        log(f"Successful examples: {successful}")
        log(f"Failed examples: {failed}")
        log(f"Predictions saved to: {args.output}")
        log(f"Execution log saved to: {args.log}")


if __name__ == "__main__":
    main()
