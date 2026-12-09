"""QuAC (allenai/quac) dataset loader and preprocessing utilities (Member 1).

Handles:
1. Loading `allenai/quac` from Hugging Face (with fallback to parquet / official JSON
   if the installed `datasets` version disables legacy dataset loading scripts).
2. Stripping the trailing `CANNOTANSWER` sentinel from passage contexts so models
   cannot exploit it as a literal text cue.
3. Flattening multi-turn dialogues into individual QA examples with optional
   conversational history and explicit `is_unanswerable` ground-truth flags.
4. Creating a balanced, reproducible evaluation subset for Pipeline A & Pipeline B.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


QUAC_VAL_JSON_URL = "https://s3.amazonaws.com/my89public/quac/val_v0.2.json"
QUAC_TRAIN_JSON_URL = "https://s3.amazonaws.com/my89public/quac/train_v0.2.json"


@dataclass
class QuACExample:
    """Single flattened QA turn from the QuAC dataset."""

    example_id: str
    dialogue_id: str
    turn_index: int
    wikipedia_page_title: str
    section_title: str
    background: str
    context: str
    question: str
    question_with_history: str
    answers: List[str]
    answer_starts: List[int]
    is_unanswerable: bool
    followup: str = ""
    yesno: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def clean_quac_context(context: str) -> str:
    """Remove trailing `CANNOTANSWER` marker appended in QuAC raw passages."""
    cleaned = re.sub(r"\s*CANNOTANSWER\s*$", "", context or "").strip()
    return cleaned


def _is_cannotanswer(answer_texts: List[str]) -> bool:
    """Return True when the ground-truth turn is unanswerable in QuAC."""
    if not answer_texts:
        return True
    non_empty = [a.strip() for a in answer_texts if a is not None]
    if not non_empty:
        return True
    # In QuAC validation, multiple annotators provide answers; majority or consensus
    # "CANNOTANSWER" denotes an unanswerable turn.
    cannot_count = sum(1 for a in non_empty if a.upper() == "CANNOTANSWER")
    return cannot_count > len(non_empty) / 2.0


def _build_question_with_history(
    title: str,
    section: str,
    prev_qa_pairs: List[tuple[str, str]],
    current_question: str,
    history_turns: int = 2,
) -> str:
    """Format current question with recent dialogue context for coreference resolution."""
    header_parts = [p for p in [title.strip(), section.strip()] if p]
    header = " - ".join(header_parts)

    recent = prev_qa_pairs[-history_turns:] if history_turns > 0 else []
    history_str = " ".join(f"Prev Q: {q} Prev A: {a}" for q, a in recent)

    segments = []
    if header:
        segments.append(f"[{header}]")
    if history_str:
        segments.append(history_str)
    segments.append(current_question.strip())
    return " ".join(segments)


def _flatten_hf_dataset(
    hf_split: Any,
    history_turns: int = 2,
    max_dialogues: Optional[int] = None,
) -> List[QuACExample]:
    """Flatten Hugging Face `allenai/quac` split into `QuACExample` records."""
    examples: List[QuACExample] = []
    for d_idx, row in enumerate(hf_split):
        if max_dialogues is not None and d_idx >= max_dialogues:
            break

        dialogue_id = str(row.get("dialogue_id", f"dlg_{d_idx}"))
        title = str(row.get("wikipedia_page_title", ""))
        section = str(row.get("section_title", ""))
        background = str(row.get("background", ""))
        context = clean_quac_context(str(row.get("context", "")))

        questions = row.get("questions", []) or []
        answers_obj = row.get("answers", {}) or {}
        all_texts = answers_obj.get("texts", []) or []
        all_starts = answers_obj.get("answer_starts", []) or []
        followups = row.get("followups", []) or []
        yesnos = row.get("yesnos", []) or []

        prev_qa_pairs: List[tuple[str, str]] = []

        for t_idx, q_text in enumerate(questions):
            raw_texts = all_texts[t_idx] if t_idx < len(all_texts) else []
            raw_starts = all_starts[t_idx] if t_idx < len(all_starts) else []

            unanswerable = _is_cannotanswer(raw_texts)
            if unanswerable:
                valid_answers: List[str] = []
                valid_starts: List[int] = []
            else:
                valid_answers = [
                    a.strip()
                    for a in raw_texts
                    if a and a.strip().upper() != "CANNOTANSWER"
                ]
                valid_starts = [int(s) for s in raw_starts] if raw_starts else []

            q_with_hist = _build_question_with_history(
                title=title,
                section=section,
                prev_qa_pairs=prev_qa_pairs,
                current_question=q_text,
                history_turns=history_turns,
            )

            examples.append(
                QuACExample(
                    example_id=f"{dialogue_id}_t{t_idx}",
                    dialogue_id=dialogue_id,
                    turn_index=t_idx,
                    wikipedia_page_title=title,
                    section_title=section,
                    background=background,
                    context=context,
                    question=q_text.strip(),
                    question_with_history=q_with_hist,
                    answers=valid_answers,
                    answer_starts=valid_starts,
                    is_unanswerable=unanswerable,
                    followup=str(followups[t_idx]) if t_idx < len(followups) else "",
                    yesno=str(yesnos[t_idx]) if t_idx < len(yesnos) else "",
                )
            )

            rep_answer = "Unanswerable" if unanswerable else (valid_answers[0] if valid_answers else "")
            prev_qa_pairs.append((q_text.strip(), rep_answer))

    return examples


def _flatten_raw_quac_json(
    json_payload: Dict[str, Any],
    history_turns: int = 2,
    max_dialogues: Optional[int] = None,
) -> List[QuACExample]:
    """Flatten official QuAC v0.2 JSON format into `QuACExample` records."""
    examples: List[QuACExample] = []
    d_count = 0
    for article in json_payload.get("data", []):
        title = str(article.get("title", ""))
        background = str(article.get("background", ""))
        section = str(article.get("section_title", ""))

        for para in article.get("paragraphs", []):
            if max_dialogues is not None and d_count >= max_dialogues:
                return examples
            d_count += 1

            context = clean_quac_context(str(para.get("context", "")))
            para_id = str(para.get("id", f"para_{d_count}"))
            prev_qa_pairs: List[tuple[str, str]] = []

            for t_idx, qa in enumerate(para.get("qas", [])):
                q_id = f"{para_id}_t{t_idx}"
                q_text = str(qa.get("question", "")).strip()
                raw_answers = qa.get("answers", []) or []
                raw_texts = [str(a.get("text", "")) for a in raw_answers]
                raw_starts = [int(a.get("answer_start", -1)) for a in raw_answers]

                unanswerable = _is_cannotanswer(raw_texts)
                if unanswerable:
                    valid_answers, valid_starts = [], []
                else:
                    valid_answers = [
                        t.strip() for t in raw_texts if t and t.strip().upper() != "CANNOTANSWER"
                    ]
                    valid_starts = raw_starts

                q_with_hist = _build_question_with_history(
                    title=title,
                    section=section,
                    prev_qa_pairs=prev_qa_pairs,
                    current_question=q_text,
                    history_turns=history_turns,
                )

                examples.append(
                    QuACExample(
                        example_id=q_id,
                        dialogue_id=para_id,
                        turn_index=t_idx,
                        wikipedia_page_title=title,
                        section_title=section,
                        background=background,
                        context=context,
                        question=q_text,
                        question_with_history=q_with_hist,
                        answers=valid_answers,
                        answer_starts=valid_starts,
                        is_unanswerable=unanswerable,
                        followup=str(qa.get("followup", "")),
                        yesno=str(qa.get("yesno", "")),
                    )
                )

                rep_answer = "Unanswerable" if unanswerable else (valid_answers[0] if valid_answers else "")
                prev_qa_pairs.append((q_text, rep_answer))

    return examples


def load_quac_examples(
    split: str = "validation",
    history_turns: int = 2,
    max_dialogues: Optional[int] = None,
    cache_dir: Optional[str] = None,
) -> List[QuACExample]:
    """Load `allenai/quac` with automatic fallbacks across `datasets` versions.

    Order of attempts:
    1. `datasets.load_dataset("allenai/quac", split=split)`
    2. `datasets.load_dataset("allenai/quac", split=split, trust_remote_code=True)`
    3. `datasets.load_dataset("allenai/quac", revision="refs/convert/parquet", split=split)`
    4. Direct download of official QuAC v0.2 JSON (`val_v0.2.json` / `train_v0.2.json`)
    """
    from datasets import load_dataset

    import datasets as hf_datasets

    errors: List[str] = []
    attempts: List[Dict[str, Any]] = [
        {"path": "allenai/quac", "split": split},
        {"path": "allenai/quac", "revision": "refs/convert/parquet", "split": split},
    ]
    try:
        major_ver = int(str(getattr(hf_datasets, "__version__", "0")).split(".")[0])
    except ValueError:
        major_ver = 0
    if major_ver < 4:
        attempts.append({"path": "allenai/quac", "split": split, "trust_remote_code": True})

    for kwargs in attempts:
        try:
            ds = load_dataset(**kwargs)
            return _flatten_hf_dataset(
                ds, history_turns=history_turns, max_dialogues=max_dialogues
            )
        except Exception as exc:  # pragma: no cover - fallback chain
            errors.append(f"{kwargs}: {exc}")

    # Fallback 4: Direct official QuAC JSON
    import requests

    url = QUAC_VAL_JSON_URL if split == "validation" else QUAC_TRAIN_JSON_URL
    cache_root = Path(cache_dir or "data_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    local_json = cache_root / f"quac_{split}_v0.2.json"

    try:
        if not local_json.exists():
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            local_json.write_bytes(resp.content)
        payload = json.loads(local_json.read_text(encoding="utf-8"))
        return _flatten_raw_quac_json(
            payload, history_turns=history_turns, max_dialogues=max_dialogues
        )
    except Exception as exc:
        errors.append(f"Direct JSON fallback ({url}): {exc}")
        raise RuntimeError(
            "Failed to load allenai/quac via all loaders:\n" + "\n".join(errors)
        ) from exc


def sample_evaluation_set(
    examples: List[QuACExample],
    num_answerable: int = 80,
    num_unanswerable: int = 20,
    seed: int = 42,
) -> List[QuACExample]:
    """Create a reproducible, stratified evaluation subset of answerable & unanswerable turns."""
    rng = random.Random(seed)
    ans = [ex for ex in examples if not ex.is_unanswerable and ex.answers]
    unans = [ex for ex in examples if ex.is_unanswerable]

    sampled_ans = rng.sample(ans, min(num_answerable, len(ans)))
    sampled_unans = rng.sample(unans, min(num_unanswerable, len(unans)))

    combined = sampled_ans + sampled_unans
    rng.shuffle(combined)
    return combined


def save_examples_json(examples: List[QuACExample], path: str | Path) -> Path:
    """Persist flattened QuAC examples to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps([ex.to_dict() for ex in examples], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path


def load_examples_json(path: str | Path) -> List[QuACExample]:
    """Reload flattened QuAC examples from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [QuACExample(**item) for item in raw]
