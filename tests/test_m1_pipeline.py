"""Unit tests for Member 1 data loading and extractive QA helpers."""

import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import torch

from part_a_extractive_qa import print_sample_test_cases
from src.data_loader import (
    _flatten_hf_dataset,
    _flatten_raw_quac_json,
    _is_cannotanswer,
    clean_quac_context,
    load_examples_json,
    sample_evaluation_set,
    save_examples_json,
)
from src.extractive_qa import ExtractiveQAPipeline, _normalize_span_key, _softmax


class TestQuACDataLoader(unittest.TestCase):
    def test_clean_quac_context_strips_trailing_cannotanswer(self):
        raw = "Marie Curie conducted pioneering research on radioactivity. CANNOTANSWER"
        self.assertEqual(
            clean_quac_context(raw),
            "Marie Curie conducted pioneering research on radioactivity.",
        )

    def test_flatten_hf_dataset_handles_answerable_and_unanswerable(self):
        fake_split = [
            {
                "dialogue_id": "d1",
                "wikipedia_page_title": "Marie Curie",
                "section_title": "Early life",
                "background": "Bio",
                "context": "She was born in Warsaw in 1867. CANNOTANSWER",
                "questions": ["Where was she born?", "What was her dog's name?"],
                "answers": {
                    "texts": [["Warsaw", "Warsaw"], ["CANNOTANSWER", "CANNOTANSWER"]],
                    "answer_starts": [[16, 16], [33, 33]],
                },
                "followups": ["y", "n"],
                "yesnos": ["x", "x"],
            }
        ]
        examples = _flatten_hf_dataset(fake_split, history_turns=2)
        self.assertEqual(len(examples), 2)

        ex0, ex1 = examples
        self.assertFalse(ex0.is_unanswerable)
        self.assertEqual(ex0.answers, ["Warsaw", "Warsaw"])
        self.assertNotIn("CANNOTANSWER", ex0.context)

        self.assertTrue(ex1.is_unanswerable)
        self.assertEqual(ex1.answers, [])
        self.assertIn("Prev Q: Where was she born?", ex1.question_with_history)
        self.assertIn("Prev A: Warsaw", ex1.question_with_history)

    def test_flatten_raw_quac_json_and_stratified_sampling(self):
        raw_json = {
            "data": [
                {
                    "title": "Test Article",
                    "section_title": "Intro",
                    "background": "",
                    "paragraphs": [
                        {
                            "id": "p1",
                            "context": "Python was created by Guido van Rossum. CANNOTANSWER",
                            "qas": [
                                {
                                    "id": "q1",
                                    "question": "Who created Python?",
                                    "answers": [{"text": "Guido van Rossum", "answer_start": 22}],
                                },
                                {
                                    "id": "q2",
                                    "question": "What is the price of tea?",
                                    "answers": [{"text": "CANNOTANSWER", "answer_start": 40}],
                                },
                            ],
                        }
                    ],
                }
            ]
        }
        examples = _flatten_raw_quac_json(raw_json)
        self.assertEqual(len(examples), 2)
        subset = sample_evaluation_set(examples, num_answerable=1, num_unanswerable=1, seed=7)
        self.assertEqual(len(subset), 2)
        self.assertEqual(sum(e.is_unanswerable for e in subset), 1)

    def test_is_cannotanswer_consensus_and_edge_cases(self):
        self.assertTrue(_is_cannotanswer([]))
        self.assertTrue(_is_cannotanswer(["CANNOTANSWER", "CANNOTANSWER", "Warsaw"]))
        self.assertFalse(_is_cannotanswer(["Warsaw", "CANNOTANSWER"]))
        self.assertFalse(_is_cannotanswer(["Warsaw", "Poland", "CANNOTANSWER"]))

    def test_save_and_load_examples_json_round_trip(self):
        examples = _flatten_raw_quac_json(
            {
                "data": [
                    {
                        "title": "Curie",
                        "section_title": "Bio",
                        "background": "",
                        "paragraphs": [
                            {
                                "id": "p1",
                                "context": "Born in Warsaw. CANNOTANSWER",
                                "qas": [
                                    {
                                        "id": "q1",
                                        "question": "Where?",
                                        "answers": [{"text": "Warsaw", "answer_start": 8}],
                                    }
                                ],
                            }
                        ],
                    }
                ]
            }
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "subset.json"
            save_examples_json(examples, out_path)
            reloaded = load_examples_json(out_path)
            self.assertEqual(reloaded, examples)


class _DummyBatch(dict):
    def __init__(self, data, seq_ids_per_window):
        super().__init__(data)
        self._seq_ids = seq_ids_per_window

    def sequence_ids(self, idx):
        return self._seq_ids[idx]


class _DummyTokenizer:
    cls_token_id = 0

    def __call__(self, question, context, **kwargs):
        # Simulate two overlapping windows over "Marie Curie lived in Warsaw."
        # Tokens per window: [CLS=0, Q=1, SEP=2, ctx_tok_0, ctx_tok_1, ctx_tok_2, ctx_tok_3]
        offsets_w0 = [(0, 0), (0, 0), (0, 0), (0, 5), (6, 11), (12, 17), (18, 20)]
        offsets_w1 = [(0, 0), (0, 0), (0, 0), (12, 17), (18, 20), (21, 27), (27, 28)]
        seq_ids = [None, 0, None, 1, 1, 1, 1]
        return _DummyBatch(
            {
                "input_ids": torch.tensor([[0, 1, 2, 10, 11, 12, 13], [0, 1, 2, 12, 13, 14, 15]]),
                "attention_mask": torch.ones((2, 7), dtype=torch.long),
                "offset_mapping": torch.tensor([offsets_w0, offsets_w1]),
                "overflow_to_sample_mapping": torch.tensor([0, 0]),
            },
            [seq_ids, seq_ids],
        )


class _DummyModel:
    def __init__(self, start_logits, end_logits):
        self._start = torch.tensor(start_logits, dtype=torch.float32)
        self._end = torch.tensor(end_logits, dtype=torch.float32)

    def __call__(self, **kwargs):
        return SimpleNamespace(start_logits=self._start, end_logits=self._end)


def _make_stub_pipeline(start_logits, end_logits, threshold=0.5):
    pipe = ExtractiveQAPipeline.__new__(ExtractiveQAPipeline)
    pipe._torch = torch
    pipe.model_name = "stub-encoder"
    pipe.device = "cpu"
    pipe.max_length = 384
    pipe.doc_stride = 128
    pipe.max_answer_length = 30
    pipe.n_best_per_window = 5
    pipe.no_answer_threshold = threshold
    pipe.tokenizer = _DummyTokenizer()
    pipe.model = _DummyModel(start_logits, end_logits)
    return pipe


class TestExtractiveQAHelpers(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        probs = _softmax([10.0, 8.0, 5.0])
        self.assertTrue(math.isclose(sum(probs), 1.0, rel_tol=1e-6))
        self.assertGreater(probs[0], probs[1])
        self.assertGreater(probs[1], probs[2])

    def test_normalize_span_key(self):
        self.assertEqual(_normalize_span_key("  Warsaw, Poland! "), "warsaw poland")

    def test_empty_context_returns_no_answer(self):
        pipe = _make_stub_pipeline([[0.0] * 7, [0.0] * 7], [[0.0] * 7, [0.0] * 7])
        res = pipe.predict("Where?", "   ", example_id="empty1")
        self.assertTrue(res.predicted_no_answer)
        self.assertEqual(res.prediction_flag, "no answer")
        self.assertEqual(res.final_answer, "no answer")
        self.assertEqual(res.top_k_candidates, [])

    def test_predict_answerable_ranks_top_k_and_deduplicates_windows(self):
        # Context: "Marie Curie lived in Warsaw."
        # Window 0: [0..2]=special, 3="Marie"(0,5), 4="Curie"(6,11), 5="lived"(12,17), 6="in"(18,20)
        # Window 1: [0..2]=special, 3="lived"(12,17), 4="in"(18,20), 5="Warsaw"(21,27), 6="."(27,28)
        start_logits = [
            [-2.0, -5.0, -5.0, 1.0, 0.0, 0.5, -1.0],
            [0.0, -5.0, -5.0, 0.2, -1.0, 6.0, -2.0],
        ]
        end_logits = [
            [-2.0, -5.0, -5.0, 0.0, 1.5, 0.5, -1.0],
            [0.0, -5.0, -5.0, 0.2, -1.0, 6.0, -2.0],
        ]
        pipe = _make_stub_pipeline(start_logits, end_logits, threshold=0.5)
        res = pipe.predict(
            "Where did Marie Curie live?",
            "Marie Curie lived in Warsaw.",
            top_k=5,
            example_id="ex_ans",
            ground_truth_answers=["Warsaw"],
            ground_truth_unanswerable=False,
        )
        self.assertFalse(res.predicted_no_answer)
        self.assertEqual(res.prediction_flag, "answerable")
        self.assertEqual(res.final_answer, "Warsaw")
        self.assertEqual(res.top_k_candidates[0].rank, 1)
        self.assertEqual(res.top_k_candidates[0].text, "Warsaw")
        # Duplicate "lived" across window 0 and window 1 should appear only once
        lived_count = sum(1 for c in res.top_k_candidates if c.text == "lived")
        self.assertLessEqual(lived_count, 1)
        total_prob = res.no_answer_confidence + sum(c.confidence for c in res.top_k_candidates)
        self.assertTrue(math.isclose(total_prob, 1.0, rel_tol=1e-6))

    def test_predict_unanswerable_triggers_no_answer_flag(self):
        # High [CLS] logits in BOTH windows -> min_null_score dominates
        start_logits = [[8.0, -5.0, -5.0, -1.0, -2.0, -2.0, -3.0]] * 2
        end_logits = [[8.0, -5.0, -5.0, -1.0, -2.0, -2.0, -3.0]] * 2
        pipe = _make_stub_pipeline(start_logits, end_logits, threshold=0.5)
        res = pipe.predict(
            "What was her dog's name?",
            "Marie Curie lived in Warsaw.",
            top_k=3,
            example_id="ex_unans",
            ground_truth_unanswerable=True,
        )
        self.assertTrue(res.predicted_no_answer)
        self.assertEqual(res.prediction_flag, "no answer")
        self.assertEqual(res.final_answer, "no answer")
        self.assertGreater(res.no_answer_confidence, 0.99)

    def test_print_sample_test_cases_and_notebook_cells(self):
        examples = _flatten_raw_quac_json(
            {
                "data": [
                    {
                        "title": "Curie",
                        "section_title": "Bio",
                        "background": "",
                        "paragraphs": [
                            {
                                "id": "p1",
                                "context": "Marie Curie lived in Warsaw. CANNOTANSWER",
                                "qas": [
                                    {
                                        "id": "q1",
                                        "question": "Where did she live?",
                                        "answers": [{"text": "Warsaw", "answer_start": 21}],
                                    },
                                    {
                                        "id": "q2",
                                        "question": "What was her pet?",
                                        "answers": [{"text": "CANNOTANSWER", "answer_start": 29}],
                                    },
                                ],
                            }
                        ],
                    }
                ]
            }
        )
        pipe = _make_stub_pipeline(
            [[-2.0, -5.0, -5.0, 1.0, 0.0, 0.5, -1.0], [0.0, -5.0, -5.0, 0.2, -1.0, 6.0, -2.0]],
            [[-2.0, -5.0, -5.0, 0.0, 1.5, 0.5, -1.0], [0.0, -5.0, -5.0, 0.2, -1.0, 6.0, -2.0]],
        )
        results = [pipe.predict(ex.question, ex.context, top_k=3, example_id=ex.example_id) for ex in examples]
        buf = io.StringIO()
        with redirect_stdout(buf):
            print_sample_test_cases(examples, results, num_answerable=1, num_unanswerable=1)
        out = buf.getvalue()
        self.assertIn("ANSWERABLE TEST CASE #1", out)
        self.assertIn("UNANSWERABLE TEST CASE #1", out)

        nb = json.loads(Path("Part_A_Pipeline_M1.ipynb").read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                src_lines = [line for line in cell["source"] if not line.lstrip().startswith("#")]
                compile("".join(src_lines), "<notebook_cell>", "exec")


if __name__ == "__main__":
    unittest.main()
