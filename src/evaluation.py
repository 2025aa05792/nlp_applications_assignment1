"""
From-scratch Information Retrieval & Extractive QA Evaluation Metrics (Member 2).
Implements Recall@K (K=1..10), MRR, MAP, Confidence Calibration diagnostics,
and Recall@K vs. K visualization without external IR metric libraries.
"""

from __future__ import annotations

import json
import re
import string
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Text Normalization & Span Relevance Matching
# ---------------------------------------------------------------------------

def normalize_answer(text: str) -> str:
    """Lowercase, remove punctuation, articles, and extra whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 overlap between a predicted span and gold answer."""
    pred_norm = normalize_answer(prediction)
    gold_norm = normalize_answer(ground_truth)

    if pred_norm == gold_norm:
        return 1.0
    if not pred_norm or not gold_norm:
        return 0.0
    if (pred_norm == "cannotanswer") != (gold_norm == "cannotanswer"):
        return 0.0

    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def is_relevant_span(
    prediction: str,
    gold_answers: List[str],
    f1_threshold: float = 0.5,
) -> bool:
    """
    Determine whether a predicted candidate span is relevant to any valid
    ground-truth answer (Exact Match after normalization OR Token F1 >= threshold).
    """
    pred_norm = normalize_answer(prediction)
    for gold in gold_answers:
        gold_norm = normalize_answer(gold)
        if pred_norm == gold_norm:
            return True
        if compute_token_f1(prediction, gold) >= f1_threshold:
            return True
    return False


# ---------------------------------------------------------------------------
# From-Scratch IR Metrics: Recall@K, MRR, MAP
# ---------------------------------------------------------------------------

def compute_recall_at_k(
    relevance_lists: List[List[int]],
    k: int,
) -> float:
    """
    Recall@K across queries:
    Fraction of queries having at least one relevant item in the top-K positions.
    """
    if not relevance_lists:
        return 0.0
    hits = 0
    for rels in relevance_lists:
        if any(r == 1 for r in rels[:k]):
            hits += 1
    return hits / len(relevance_lists)


def compute_mrr(
    relevance_lists: List[List[int]],
    max_k: int = 10,
) -> float:
    """
    Mean Reciprocal Rank (MRR):
    Mean of (1 / rank_of_first_relevant_item) across all queries (0 if none in top-K).
    """
    if not relevance_lists:
        return 0.0
    rr_sum = 0.0
    for rels in relevance_lists:
        for idx, rel in enumerate(rels[:max_k], start=1):
            if rel == 1:
                rr_sum += 1.0 / idx
                break
    return rr_sum / len(relevance_lists)


def compute_average_precision(
    relevance_list: List[int],
    max_k: int = 10,
) -> float:
    """
    Average Precision (AP@K) for a single query:
    AP = (1 / |R|) * sum_{k=1..K} (Precision@k * rel_k)
    where |R| is the total number of relevant candidates in top-K (0 if none).
    """
    truncated = relevance_list[:max_k]
    total_relevant = sum(truncated)
    if total_relevant == 0:
        return 0.0

    cum_relevant = 0
    precision_sum = 0.0
    for rank, rel in enumerate(truncated, start=1):
        if rel == 1:
            cum_relevant += 1
            precision_sum += cum_relevant / rank
    return precision_sum / total_relevant


def compute_map(
    relevance_lists: List[List[int]],
    max_k: int = 10,
) -> float:
    """Mean Average Precision (MAP@K) across all queries."""
    if not relevance_lists:
        return 0.0
    ap_scores = [compute_average_precision(rels, max_k=max_k) for rels in relevance_lists]
    return sum(ap_scores) / len(ap_scores)


# ---------------------------------------------------------------------------
# Schema-Matched Loader & Pipeline A Evaluator
# ---------------------------------------------------------------------------

def _extract_gold_answers(record: Dict[str, Any]) -> List[str]:
    """Extract list of gold answer strings from a QuAC subset or prediction item."""
    for key in ("answers", "ground_truth_answers", "gold_answers"):
        if key in record:
            ans = record[key]
            if isinstance(ans, dict) and "texts" in ans:
                return [str(t) for t in ans["texts"] if t is not None]
            if isinstance(ans, list):
                return [str(t) for t in ans if t is not None]
    if "answer" in record and record["answer"] is not None:
        return [str(record["answer"])]
    return ["CANNOTANSWER"]


def _extract_ranked_candidates(pred_record: Dict[str, Any]) -> List[Tuple[str, Optional[float]]]:
    """Extract ordered (span_text, confidence) pairs from a Pipeline A prediction item."""
    raw_list = None
    for key in ("top_k_candidates", "top_k_predictions", "predictions", "candidates", "top_k"):
        if key in pred_record and isinstance(pred_record[key], list):
            raw_list = pred_record[key]
            break

    if raw_list is None:
        if "final_answer" in pred_record:
            return [(str(pred_record["final_answer"]), None)]
        return []

    parsed: List[Tuple[str, Optional[float]]] = []
    for item in raw_list:
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("answer") or item.get("span") or "")
            score = item.get("confidence")
            if score is None:
                score = item.get("score") if item.get("score") is not None else item.get("probability")
            parsed.append((text, float(score) if score is not None else None))
        else:
            parsed.append((str(item), None))
    return parsed


def evaluate_pipeline_a(
    eval_subset_path: str | Path = "outputs/quac_eval_subset.json",
    predictions_path: str | Path = "outputs/pipeline_a_predictions.json",
    max_k: int = 10,
    f1_threshold: float = 0.5,
    exclude_unanswerable: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate Pipeline A predictions against ground-truth QuAC subset.
    Returns dictionary containing Recall@1..K, marginal gains, MRR, MAP,
    strict Exact Match Recall@1/MRR comparison, and confidence calibration diagnostics.
    """
    eval_data = json.loads(Path(eval_subset_path).read_text(encoding="utf-8"))
    pred_data = json.loads(Path(predictions_path).read_text(encoding="utf-8"))

    eval_records = eval_data if isinstance(eval_data, list) else eval_data.get("data", [])
    pred_records = pred_data.get("predictions", []) if isinstance(pred_data, dict) else pred_data

    pred_by_id: Dict[str, Dict[str, Any]] = {}
    for p in pred_records:
        if isinstance(p, dict):
            pid = p.get("example_id") or p.get("id") or p.get("turn_id")
            if pid is not None:
                pred_by_id[str(pid)] = p

    relevance_lists_f1: List[List[int]] = []
    relevance_lists_em: List[List[int]] = []
    top1_scores_correct: List[float] = []
    top1_scores_incorrect: List[float] = []
    rank1_vs_rank23_gaps: List[float] = []
    total_queries = 0
    unanswerable_count = 0

    for idx, gold_rec in enumerate(eval_records):
        gold_answers = _extract_gold_answers(gold_rec)
        is_unans = bool(gold_rec.get("is_unanswerable")) or all(
            normalize_answer(g) == "cannotanswer" for g in gold_answers
        )
        if is_unans:
            unanswerable_count += 1
            if exclude_unanswerable:
                continue

        qid = gold_rec.get("example_id") or gold_rec.get("id") or gold_rec.get("turn_id")
        if qid is not None and str(qid) in pred_by_id:
            pred_rec = pred_by_id[str(qid)]
        elif idx < len(pred_records):
            pred_rec = pred_records[idx]
        else:
            continue

        candidates = _extract_ranked_candidates(pred_rec)[:max_k]

        # If model explicitly abstained (predicted_no_answer=True), prepend CANNOTANSWER at rank 1
        if pred_rec.get("predicted_no_answer") is True:
            no_ans_conf = pred_rec.get("no_answer_confidence")
            candidates = [("CANNOTANSWER", float(no_ans_conf) if no_ans_conf is not None else None)] + candidates[: max_k - 1]

        rels_f1 = [
            1 if is_relevant_span(span_text, gold_answers, f1_threshold=f1_threshold) else 0
            for span_text, _ in candidates
        ]
        rels_em = [
            1 if is_relevant_span(span_text, gold_answers, f1_threshold=1.0) else 0
            for span_text, _ in candidates
        ]

        if len(rels_f1) < max_k:
            rels_f1.extend([0] * (max_k - len(rels_f1)))
            rels_em.extend([0] * (max_k - len(rels_em)))

        relevance_lists_f1.append(rels_f1)
        relevance_lists_em.append(rels_em)
        total_queries += 1

        # Confidence calibration tracking (for Critical Analysis 2)
        if candidates and candidates[0][1] is not None:
            s1 = candidates[0][1]
            if rels_f1[0] == 1:
                top1_scores_correct.append(s1)
            else:
                top1_scores_incorrect.append(s1)
                for r_idx in (1, 2):
                    if r_idx < len(candidates) and rels_f1[r_idx] == 1 and candidates[r_idx][1] is not None:
                        rank1_vs_rank23_gaps.append(s1 - candidates[r_idx][1])
                        break

    recall_at_k = {
        k: round(compute_recall_at_k(relevance_lists_f1, k), 4)
        for k in range(1, max_k + 1)
    }
    strict_em_recall_at_k = {
        k: round(compute_recall_at_k(relevance_lists_em, k), 4)
        for k in range(1, max_k + 1)
    }
    marginal_gains = {
        k: round(recall_at_k[k] - (recall_at_k[k - 1] if k > 1 else 0.0), 4)
        for k in range(1, max_k + 1)
    }
    mrr_score = round(compute_mrr(relevance_lists_f1, max_k=max_k), 4)
    map_score = round(compute_map(relevance_lists_f1, max_k=max_k), 4)
    strict_em_mrr = round(compute_mrr(relevance_lists_em, max_k=max_k), 4)

    mean_conf_correct = (
        round(sum(top1_scores_correct) / len(top1_scores_correct), 4)
        if top1_scores_correct else None
    )
    mean_conf_incorrect = (
        round(sum(top1_scores_incorrect) / len(top1_scores_incorrect), 4)
        if top1_scores_incorrect else None
    )
    mean_top1_top23_margin = (
        round(sum(rank1_vs_rank23_gaps) / len(rank1_vs_rank23_gaps), 4)
        if rank1_vs_rank23_gaps else None
    )

    return {
        "num_evaluated_queries": total_queries,
        "num_unanswerable_queries": unanswerable_count,
        "f1_relevance_threshold": f1_threshold,
        "recall_at_k": recall_at_k,
        "strict_em_recall_at_k": strict_em_recall_at_k,
        "marginal_recall_gain": marginal_gains,
        "mrr": mrr_score,
        "strict_em_mrr": strict_em_mrr,
        "map": map_score,
        "calibration_diagnostics": {
            "mean_top1_confidence_when_correct": mean_conf_correct,
            "mean_top1_confidence_when_incorrect": mean_conf_incorrect,
            "mean_confidence_gap_when_gold_at_rank_2_or_3": mean_top1_top23_margin,
            "gold_in_rank_2_or_3_count": len(rank1_vs_rank23_gaps),
        },
    }


# ---------------------------------------------------------------------------
# Recall@K vs. K Line Plot
# ---------------------------------------------------------------------------

def plot_recall_at_k(
    recall_at_k: Dict[int, float],
    mrr: float,
    map_score: float,
    output_path: str | Path = "outputs/recall_at_k_curve.png",
    strict_em_recall_at_k: Optional[Dict[int, float]] = None,
) -> Path:
    """Generate and save Recall@K vs. K (1..10) line plot with annotations."""
    ks = sorted(int(k) for k in recall_at_k.keys())
    recalls = [recall_at_k[k] for k in ks]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    ax.plot(
        ks,
        recalls,
        marker="o",
        linewidth=2.3,
        markersize=7,
        color="#1f77b4",
        label="Recall@K (Token F1 >= 0.5)",
    )

    for k, val in zip(ks, recalls):
        ax.annotate(
            f"{val:.3f}",
            (k, val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            color="#1a1a1a",
        )

    if strict_em_recall_at_k:
        em_recalls = [strict_em_recall_at_k[k] for k in ks]
        ax.plot(
            ks,
            em_recalls,
            marker="s",
            linestyle="--",
            linewidth=1.8,
            markersize=6,
            color="#ff7f0e",
            label="Strict Exact Match Recall@K",
        )

    ax.set_title(
        f"Pipeline A (Extractive QA on QuAC): Recall@K vs. K  |  MRR={mrr:.3f}, MAP={map_score:.3f}",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Cutoff Rank (K)", fontsize=10.5)
    ax.set_ylabel("Recall@K", fontsize=10.5)
    ax.set_xticks(ks)
    ax.set_ylim(0.0, min(1.05, max(recalls) + 0.14 if recalls else 1.0))
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    plt.close(fig)
    return out_file