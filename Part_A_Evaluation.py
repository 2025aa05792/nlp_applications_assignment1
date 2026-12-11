"""
Runner script for Pipeline A Evaluation & Critical Analysis (Member 2).
Computes Recall@1..10, MRR, MAP, saves JSON report, and plots Recall@K curve.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.evaluation import evaluate_pipeline_a, plot_recall_at_k


def main() -> None:
    eval_subset_path = Path("outputs/quac_eval_subset.json")
    predictions_path = Path("outputs/pipeline_a_predictions.json")
    metrics_out_path = Path("outputs/pipeline_a_eval_metrics.json")
    plot_out_path = Path("outputs/recall_at_k_curve.png")

    results = evaluate_pipeline_a(
        eval_subset_path=eval_subset_path,
        predictions_path=predictions_path,
        max_k=10,
        f1_threshold=0.5,
    )

    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    saved_plot = plot_recall_at_k(
        recall_at_k=results["recall_at_k"],
        mrr=results["mrr"],
        map_score=results["map"],
        output_path=plot_out_path,
        strict_em_recall_at_k=results["strict_em_recall_at_k"],
    )

    print("=== Pipeline A Evaluation Summary (M2) ===")
    print(f"Evaluated Queries : {results['num_evaluated_queries']} (Unanswerable: {results['num_unanswerable_queries']})")
    print(f"MRR (F1 >= 0.5)   : {results['mrr']:.4f}  |  Strict EM MRR: {results['strict_em_mrr']:.4f}")
    print(f"MAP (F1 >= 0.5)   : {results['map']:.4f}")
    print("\nRecall@K & Marginal Gains:")
    for k, rec in results["recall_at_k"].items():
        gain = results["marginal_recall_gain"][k]
        em_rec = results["strict_em_recall_at_k"][k]
        print(f"  K={k:2d} | Recall@{k:<2d} = {rec:.4f} (Δ = +{gain:.4f})  |  Strict EM = {em_rec:.4f}")

    cal = results["calibration_diagnostics"]
    print("\nConfidence Calibration Diagnostics:")
    print(f"  Mean Top-1 Confidence (Correct)   : {cal['mean_top1_confidence_when_correct']}")
    print(f"  Mean Top-1 Confidence (Incorrect) : {cal['mean_top1_confidence_when_incorrect']}")
    print(f"  Gold at Rank 2 or 3 Count         : {cal['gold_in_rank_2_or_3_count']}")
    print(f"  Mean Conf Gap (Rank1 - Gold@2/3)  : {cal['mean_confidence_gap_when_gold_at_rank_2_or_3']}")
    print(f"\nSaved metrics JSON -> {metrics_out_path}")
    print(f"Saved Recall@K plot -> {saved_plot}")


if __name__ == "__main__":
    main()