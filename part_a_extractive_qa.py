"""Member 1 Runner: QuAC Data Loading + Pipeline A (Extractive QA).

Executes:
1. Loads `allenai/quac` validation split via `src.data_loader`.
2. Creates a stratified evaluation set (answerable + unanswerable turns).
3. Runs `ExtractiveQAPipeline` (`deepset/roberta-base-squad2` by default) to produce
   ranked Top-K (K=10) candidate spans with calibrated confidence scores and
   explicit `"no answer"` flags.
4. Prints clear test-case input/output examples (for Part C screenshots).
5. Saves predictions to `outputs/pipeline_a_predictions.json` for Member 2's
   from-scratch Recall@K, MRR, MAP, and calibration analysis.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from tqdm import tqdm

from src.data_loader import (
    QuACExample,
    load_quac_examples,
    sample_evaluation_set,
    save_examples_json,
)
from src.extractive_qa import DEFAULT_MODEL_NAME, ExtractiveQAPipeline, ExtractiveQAResult


def print_sample_test_cases(
    examples: List[QuACExample],
    results: List[ExtractiveQAResult],
    num_answerable: int = 2,
    num_unanswerable: int = 2,
) -> None:
    """Display formatted test cases (inputs + Top-K outputs) for verification & screenshots."""
    ans_shown = 0
    unans_shown = 0

    print("\n" + "=" * 80)
    print("PIPELINE A (EXTRACTIVE QA) — SAMPLE TEST CASES (INPUTS & OUTPUTS)")
    print("=" * 80)

    for ex, res in zip(examples, results):
        if ex.is_unanswerable and unans_shown < num_unanswerable:
            unans_shown += 1
            label = f"UNANSWERABLE TEST CASE #{unans_shown}"
        elif (not ex.is_unanswerable) and ans_shown < num_answerable:
            ans_shown += 1
            label = f"ANSWERABLE TEST CASE #{ans_shown}"
        else:
            continue

        print(f"\n--- {label} (ID: {ex.example_id}) ---")
        print(f"Topic / Section : {ex.wikipedia_page_title} | {ex.section_title}")
        print(f"Context (snippet): {ex.context[:280].replace(chr(10), ' ')}...")
        print(f"Question         : {ex.question}")
        print(f"Question + Hist  : {ex.question_with_history}")
        print(
            "Ground Truth     : "
            + ("CANNOTANSWER" if ex.is_unanswerable else str(ex.answers))
        )
        print(
            f"Predicted Flag   : {res.prediction_flag.upper()} "
            f"(no_answer_conf={res.no_answer_confidence:.4f}, "
            f"null_diff={res.null_score_diff:.4f})"
        )
        print(f"Final Answer     : {res.final_answer}")
        print("Top-K Candidates :")
        for cand in res.top_k_candidates[:5]:
            print(
                f"  Rank {cand.rank:2d} | conf={cand.confidence:.4f} "
                f"| raw={cand.raw_score:6.2f} | {cand.text}"
            )

        if ans_shown >= num_answerable and unans_shown >= num_unanswerable:
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Member 1: QuAC + Pipeline A Extractive QA")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Hugging Face QA encoder model")
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument("--num-answerable", type=int, default=80)
    parser.add_argument("--num-unanswerable", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--history-turns", type=int, default=2)
    parser.add_argument("--use-history", action="store_true", default=True)
    parser.add_argument("--no-history", dest="use_history", action="store_false")
    parser.add_argument("--no-answer-threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Loading allenai/quac ({args.split} split)...")
    all_examples = load_quac_examples(
        split=args.split,
        history_turns=args.history_turns,
    )
    print(f"      Loaded {len(all_examples)} total turns.")

    eval_examples = sample_evaluation_set(
        all_examples,
        num_answerable=args.num_answerable,
        num_unanswerable=args.num_unanswerable,
        seed=args.seed,
    )
    eval_path = save_examples_json(eval_examples, out_dir / "quac_eval_subset.json")
    print(
        f"[2/4] Sampled {len(eval_examples)} evaluation turns "
        f"({sum(not e.is_unanswerable for e in eval_examples)} answerable, "
        f"{sum(e.is_unanswerable for e in eval_examples)} unanswerable) -> {eval_path}"
    )

    print(f"[3/4] Initializing Extractive QA pipeline ({args.model})...")
    qa_pipeline = ExtractiveQAPipeline(
        model_name=args.model,
        no_answer_threshold=args.no_answer_threshold,
    )

    results: List[ExtractiveQAResult] = []
    for ex in tqdm(eval_examples, desc="Running Pipeline A"):
        q_input = ex.question_with_history if args.use_history else ex.question
        res = qa_pipeline.predict(
            question=q_input,
            context=ex.context,
            top_k=args.top_k,
            example_id=ex.example_id,
            ground_truth_answers=ex.answers,
            ground_truth_unanswerable=ex.is_unanswerable,
        )
        results.append(res)

    preds_path = out_dir / "pipeline_a_predictions.json"
    payload = {
        "model_name": args.model,
        "top_k": args.top_k,
        "no_answer_threshold": args.no_answer_threshold,
        "use_history": args.use_history,
        "num_examples": len(results),
        "predictions": [r.to_dict() for r in results],
    }
    preds_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Quick summary for Member 1 sanity check
    unans_acc = sum(
        1 for r in results if r.predicted_no_answer == r.ground_truth_unanswerable
    ) / max(len(results), 1)
    print(f"[4/4] Saved Pipeline A predictions -> {preds_path}")
    print(f"      Answerability classification accuracy (no-answer vs answerable): {unans_acc:.2%}")

    print_sample_test_cases(eval_examples, results)


if __name__ == "__main__":
    main()
