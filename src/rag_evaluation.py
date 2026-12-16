"""LLM-as-a-Judge metrics for Part B generative RAG predictions.

Faithfulness is judged against the evidence supplied to the generator. Answer
relevance is judged from the question and answer only, so a fluent but off-topic
answer is penalised even if it is well written.
"""

from __future__ import annotations

import json
import re
import time
from statistics import mean
from typing import Any, Callable, Dict, Iterable, List, Optional


FAITHFULNESS_SYSTEM_PROMPT = """You are a strict RAG faithfulness evaluator.
Judge whether the answer is fully supported by the supplied evidence. Do not use
outside knowledge. Penalise invented facts, unsupported inferences, and claims
that cannot be verified from the evidence. An answer of `Unanswerable` receives
a high score only when the evidence does not support a direct answer.

Return only JSON: {"score": <integer 1-5>, "reason": "<brief reason>"}.
Score 5 means every claim is grounded; 1 means clearly hallucinated."""

RELEVANCE_SYSTEM_PROMPT = """You are a strict answer-relevance evaluator.
Judge only how directly the answer addresses the user's question. Do not use or
assume any external context. Penalise answers that are off-topic, evasive,
redundant, circular, or merely fluent without answering the question. An answer
of `Unanswerable` is an abstention, not an off-topic answer.

Apply these rules consistently:
- A concise entity, title, date, place, name, number, or yes/no response can
  receive a 5 when it directly supplies the requested fact. Do not demand a
  full-sentence restatement of the question.
- For an open-ended question (for example, asking for interesting aspects), one
  or more specific, salient facts that answer the request can receive a 5.
- `Unanswerable` directly responds by abstaining. Give it a 4 when it is a
  clear, concise abstention; faithfulness, not relevance, determines whether
  that abstention was justified by the evidence.

Return only JSON: {"score": <integer 1-5>, "reason": "<brief reason>"}.
Score 5 means concise and directly responsive; 1 means non-responsive."""


def _evidence_text(record: Dict[str, Any]) -> str:
    """Use the chunks actually passed to generation, with a safe fallback."""
    chunks = record.get("retrieved_context") or []
    if isinstance(chunks, str):
        chunks = [chunks]
    cleaned = [str(chunk).strip() for chunk in chunks if str(chunk).strip()]
    if cleaned:
        return "\n\n".join(
            f"[Evidence {index}] {chunk}" for index, chunk in enumerate(cleaned, 1)
        )
    return str(record.get("context") or "").strip()


def _parse_judge_response(response: str) -> Dict[str, Any]:
    """Parse JSON output while tolerating a markdown fence from local models."""
    text = (response or "").strip()
    match = re.search(r"\{\s*\"score\"\s*:\s*([1-5])\s*,\s*\"reason\"\s*:\s*\"(.*?)\"\s*\}", text, re.DOTALL)
    if match:
        return {"score": int(match.group(1)), "reason": match.group(2).strip()}
    try:
        parsed = json.loads(text)
        score = int(parsed["score"])
        if score not in range(1, 6):
            raise ValueError("score must be from 1 through 5")
        return {"score": score, "reason": str(parsed.get("reason", "")).strip()}
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"Judge did not return the required JSON: {text!r}") from error


def _ask_judge(
    client: Any, prompt: str, system_prompt: str, retries: int = 2
) -> Dict[str, Any]:
    """Call the local judge with bounded retries for transient Ollama delays."""
    last_error = None
    for attempt in range(retries + 1):
        try:
            raw = client.chat(prompt=prompt, system_prompt=system_prompt, temperature=0)
            break
        except Exception as error:
            last_error = error
            if attempt == retries:
                raise RuntimeError(
                    f"Judge request failed after {retries + 1} attempts: {error}"
                ) from error
            time.sleep(2 * (attempt + 1))
    parsed = _parse_judge_response(raw)
    parsed["raw_response"] = raw
    parsed["normalized_score"] = round((parsed["score"] - 1) / 4, 4)
    return parsed


def judge_faithfulness(
    record: Dict[str, Any], client: Any, retries: int = 2
) -> Dict[str, Any]:
    answer = str(record.get("generated_answer") or "").strip()
    prompt = f"""Evidence available to the RAG generator:
{_evidence_text(record)}

Question:
{record.get('question', '')}

Answer to evaluate:
{answer}
"""
    return _ask_judge(client, prompt, FAITHFULNESS_SYSTEM_PROMPT, retries=retries)


def judge_answer_relevance(
    record: Dict[str, Any], client: Any, retries: int = 2
) -> Dict[str, Any]:
    answer = str(record.get("generated_answer") or "").strip()
    prompt = f"""Question:
{record.get('question', '')}

Answer to evaluate:
{answer}
"""
    return _ask_judge(client, prompt, RELEVANCE_SYSTEM_PROMPT, retries=retries)


def _result(rows: List[Dict[str, Any]], skipped: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "summary": {
            "evaluated_examples": len(rows),
            "skipped_examples": len(skipped),
            "faithfulness_mean_1_to_5": round(mean(row["faithfulness"]["score"] for row in rows), 4) if rows else None,
            "faithfulness_mean_0_to_1": round(mean(row["faithfulness"]["normalized_score"] for row in rows), 4) if rows else None,
            "answer_relevance_mean_1_to_5": round(mean(row["answer_relevance"]["score"] for row in rows), 4) if rows else None,
            "answer_relevance_mean_0_to_1": round(mean(row["answer_relevance"]["normalized_score"] for row in rows), 4) if rows else None,
        },
        "per_example": rows,
        "skipped": skipped,
    }


def evaluate_pipeline_b(
    predictions: Iterable[Dict[str, Any]],
    client: Any,
    retries: int = 2,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    initial_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Evaluate successful Pipeline B records and return detailed, auditable data."""
    rows: List[Dict[str, Any]] = list(initial_rows or [])
    skipped: List[Dict[str, Any]] = []
    for record in predictions:
        if record.get("status") != "success" or not record.get("generated_answer"):
            skipped.append({
                "example_id": record.get("example_id"),
                "reason": record.get("error") or "No successful generated answer",
            })
            if progress_callback:
                progress_callback(_result(rows, skipped))
            continue
        try:
            faithfulness = judge_faithfulness(record, client, retries=retries)
            relevance = judge_answer_relevance(record, client, retries=retries)
            rows.append({
                "example_id": record.get("example_id"),
                "question": record.get("question"),
                "generated_answer": record.get("generated_answer"),
                "faithfulness": faithfulness,
                "answer_relevance": relevance,
            })
        except Exception as error:
            skipped.append({"example_id": record.get("example_id"), "reason": str(error)})
        if progress_callback:
            progress_callback(_result(rows, skipped))

    return _result(rows, skipped)
