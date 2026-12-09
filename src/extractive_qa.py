"""Pipeline A: Encoder-based Extractive QA with Top-K ranking & 'no answer' flag (Member 1).

Uses a SQuAD v2.0-capable encoder model (default: `deepset/roberta-base-squad2`)
with sliding-window tokenization (`doc_stride`) to handle long QuAC passages,
explicit null (`[CLS]`) scoring for unanswerable questions, and softmax-calibrated
confidence scores across Top-K candidate spans + the null option.
"""

from __future__ import annotations

import math
import re
import string
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence


DEFAULT_MODEL_NAME = "deepset/roberta-base-squad2"


@dataclass
class CandidateAnswer:
    """Single ranked candidate span returned by Pipeline A."""

    rank: int
    text: str
    confidence: float
    raw_score: float
    start_char: int
    end_char: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractiveQAResult:
    """Full output of Pipeline A for one QuAC question-context pair."""

    example_id: str
    question: str
    prediction_flag: str  # "no answer" or "answerable"
    predicted_no_answer: bool
    final_answer: str
    no_answer_confidence: float
    null_score_diff: float
    top_k_candidates: List[CandidateAnswer]
    ground_truth_answers: List[str]
    ground_truth_unanswerable: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "example_id": self.example_id,
            "question": self.question,
            "prediction_flag": self.prediction_flag,
            "predicted_no_answer": self.predicted_no_answer,
            "final_answer": self.final_answer,
            "no_answer_confidence": self.no_answer_confidence,
            "null_score_diff": self.null_score_diff,
            "top_k_candidates": [c.to_dict() for c in self.top_k_candidates],
            "ground_truth_answers": self.ground_truth_answers,
            "ground_truth_unanswerable": self.ground_truth_unanswerable,
        }


def _normalize_span_key(text: str) -> str:
    """Light normalization used solely to deduplicate overlapping window spans."""
    text = text.lower().strip()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    return re.sub(r"\s+", " ", text).strip()


def _softmax(scores: Sequence[float]) -> List[float]:
    """Numerically stable softmax over raw logit sums."""
    if not scores:
        return []
    max_s = max(scores)
    exps = [math.exp(s - max_s) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


class ExtractiveQAPipeline:
    """Encoder-based Extractive QA pipeline returning Top-K spans and 'no answer' flag."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
        max_length: int = 384,
        doc_stride: int = 128,
        max_answer_length: int = 60,
        n_best_per_window: int = 20,
        no_answer_threshold: float = 0.5,
    ) -> None:
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self._torch = torch
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.doc_stride = doc_stride
        self.max_answer_length = max_answer_length
        self.n_best_per_window = n_best_per_window
        self.no_answer_threshold = no_answer_threshold

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForQuestionAnswering.from_pretrained(model_name)
        except Exception as exc:
            # Public models fail with 401 if an expired HF token is cached locally;
            # transformers wraps the 401/expired RepositoryNotFoundError inside an
            # OSError whose __cause__ holds the actual 401/expired details.
            chain_msgs: List[str] = []
            cur: Optional[BaseException] = exc
            seen: set[int] = set()
            while cur is not None and id(cur) not in seen:
                seen.add(id(cur))
                chain_msgs.append(str(cur).lower())
                cur = cur.__cause__ or cur.__context__
            full_msg = " ".join(chain_msgs)

            if any(k in full_msg for k in ("401", "expired", "unauthorized", "hf auth login")):
                import os
                import huggingface_hub.constants as hf_constants

                print("      Detected expired/invalid HF token; retrying anonymously (token=False)...")
                prev_flag = getattr(hf_constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False)
                prev_env = os.environ.get("HF_HUB_DISABLE_IMPLICIT_TOKEN")
                hf_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True
                os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name, token=False)
                    self.model = AutoModelForQuestionAnswering.from_pretrained(
                        model_name, token=False
                    )
                finally:
                    hf_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = prev_flag
                    if prev_env is None:
                        os.environ.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
                    else:
                        os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = prev_env
            else:
                raise
        self.model.to(self.device)
        self.model.eval()

    def predict(
        self,
        question: str,
        context: str,
        top_k: int = 10,
        example_id: str = "",
        ground_truth_answers: Optional[List[str]] = None,
        ground_truth_unanswerable: bool = False,
    ) -> ExtractiveQAResult:
        """Run extractive QA and return ranked Top-K candidates + 'no answer' decision."""
        if not context or not context.strip():
            return ExtractiveQAResult(
                example_id=example_id,
                question=question,
                prediction_flag="no answer",
                predicted_no_answer=True,
                final_answer="no answer",
                no_answer_confidence=1.0,
                null_score_diff=0.0,
                top_k_candidates=[],
                ground_truth_answers=ground_truth_answers or [],
                ground_truth_unanswerable=ground_truth_unanswerable,
            )

        encoded = self.tokenizer(
            question,
            context,
            truncation="only_second",
            max_length=self.max_length,
            stride=self.doc_stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            padding="max_length",
            return_tensors="pt",
        )

        offset_mappings = encoded.pop("offset_mapping")
        _ = encoded.pop("overflow_to_sample_mapping")

        model_inputs = {k: v.to(self.device) for k, v in encoded.items()}
        with self._torch.inference_mode():
            outputs = self.model(**model_inputs)
        start_logits_all = outputs.start_logits.cpu().tolist()
        end_logits_all = outputs.end_logits.cpu().tolist()

        min_null_score: Optional[float] = None
        raw_candidates: List[Dict[str, Any]] = []

        cls_token_id = self.tokenizer.cls_token_id
        num_windows = len(start_logits_all)

        for w_idx in range(num_windows):
            start_logits = start_logits_all[w_idx]
            end_logits = end_logits_all[w_idx]
            input_ids = encoded["input_ids"][w_idx].tolist()
            offsets = offset_mappings[w_idx].tolist()
            sequence_ids = encoded.sequence_ids(w_idx)

            # Locate [CLS] / <s> index for null (unanswerable) score
            cls_idx = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0
            window_null_score = float(start_logits[cls_idx] + end_logits[cls_idx])
            if min_null_score is None or window_null_score < min_null_score:
                min_null_score = window_null_score

            # Identify context token indices (sequence_id == 1)
            context_indices = [i for i, sid in enumerate(sequence_ids) if sid == 1]
            if not context_indices:
                continue

            # Pick top start and end indices within context tokens
            top_starts = sorted(
                context_indices, key=lambda i: start_logits[i], reverse=True
            )[: self.n_best_per_window]
            top_ends = sorted(
                context_indices, key=lambda i: end_logits[i], reverse=True
            )[: self.n_best_per_window]

            for s_idx in top_starts:
                for e_idx in top_ends:
                    if e_idx < s_idx:
                        continue
                    if (e_idx - s_idx + 1) > self.max_answer_length:
                        continue
                    start_char, _ = offsets[s_idx]
                    _, end_char = offsets[e_idx]
                    if start_char == 0 and end_char == 0:
                        continue
                    if end_char <= start_char:
                        continue

                    span_text = context[start_char:end_char].strip()
                    if not span_text:
                        continue

                    raw_candidates.append(
                        {
                            "text": span_text,
                            "norm_key": _normalize_span_key(span_text),
                            "raw_score": float(start_logits[s_idx] + end_logits[e_idx]),
                            "start_char": int(start_char),
                            "end_char": int(end_char),
                        }
                    )

        # Deduplicate overlapping spans from sliding windows, retaining highest raw_score
        best_by_key: Dict[str, Dict[str, Any]] = {}
        for cand in raw_candidates:
            key = cand["norm_key"] or cand["text"]
            if key not in best_by_key or cand["raw_score"] > best_by_key[key]["raw_score"]:
                best_by_key[key] = cand

        sorted_cands = sorted(
            best_by_key.values(), key=lambda c: c["raw_score"], reverse=True
        )[:top_k]

        null_score = min_null_score if min_null_score is not None else 0.0

        # Joint softmax over [null_score, cand_1, ..., cand_K] for calibrated probabilities
        probs = _softmax([null_score] + [c["raw_score"] for c in sorted_cands])
        no_answer_conf = float(probs[0]) if probs else 1.0

        top_k_candidates = [
            CandidateAnswer(
                rank=idx + 1,
                text=c["text"],
                confidence=float(probs[idx + 1]),
                raw_score=c["raw_score"],
                start_char=c["start_char"],
                end_char=c["end_char"],
            )
            for idx, c in enumerate(sorted_cands)
        ]

        best_span_score = sorted_cands[0]["raw_score"] if sorted_cands else float("-inf")
        null_score_diff = float(null_score - best_span_score)

        predicted_no_answer = (not top_k_candidates) or (
            no_answer_conf >= self.no_answer_threshold
        )
        prediction_flag = "no answer" if predicted_no_answer else "answerable"
        final_answer = "no answer" if predicted_no_answer else top_k_candidates[0].text

        return ExtractiveQAResult(
            example_id=example_id,
            question=question,
            prediction_flag=prediction_flag,
            predicted_no_answer=predicted_no_answer,
            final_answer=final_answer,
            no_answer_confidence=no_answer_conf,
            null_score_diff=null_score_diff,
            top_k_candidates=top_k_candidates,
            ground_truth_answers=ground_truth_answers or [],
            ground_truth_unanswerable=ground_truth_unanswerable,
        )
