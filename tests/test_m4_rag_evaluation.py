"""Tests for the M4 Pipeline B judge evaluator; no Ollama service is required."""

import unittest

from src.rag_evaluation import _parse_judge_response, evaluate_pipeline_b


class FakeJudgeClient:
    def __init__(self):
        self.prompts = []

    def chat(self, prompt, system_prompt=None, temperature=0):
        self.prompts.append((prompt, system_prompt, temperature))
        if "faithfulness evaluator" in system_prompt:
            return '{"score": 5, "reason": "All claims appear in the evidence."}'
        return '{"score": 4, "reason": "Direct but slightly terse."}'


class FailingJudgeClient:
    def chat(self, prompt, system_prompt=None, temperature=0):
        raise RuntimeError("temporary local model failure")


class TestM4RAGEvaluation(unittest.TestCase):
    def test_parse_json_and_fenced_json(self):
        self.assertEqual(_parse_judge_response('{"score": 3, "reason": "mixed"}')["score"], 3)
        self.assertEqual(
            _parse_judge_response('```json\n{"score": 4, "reason": "grounded"}\n```')["reason"],
            "grounded",
        )

    def test_evaluate_uses_retrieved_evidence_and_skips_failures(self):
        client = FakeJudgeClient()
        result = evaluate_pipeline_b([
            {
                "example_id": "ok-1", "status": "success", "question": "Where?",
                "generated_answer": "In Warsaw.",
                "retrieved_context": ["Marie Curie lived in Warsaw."],
                "context": "A longer original passage.",
            },
            {"example_id": "bad-1", "status": "error", "error": "Ollama unavailable"},
        ], client)
        self.assertEqual(result["summary"]["evaluated_examples"], 1)
        self.assertEqual(result["summary"]["skipped_examples"], 1)
        self.assertEqual(result["summary"]["faithfulness_mean_1_to_5"], 5)
        self.assertEqual(result["summary"]["answer_relevance_mean_0_to_1"], 0.75)
        self.assertIn("[Evidence 1] Marie Curie lived in Warsaw.", client.prompts[0][0])
        self.assertNotIn("A longer original passage.", client.prompts[0][0])

    def test_evaluate_records_a_failed_judge_without_stopping(self):
        result = evaluate_pipeline_b([{
            "example_id": "slow-1", "status": "success", "question": "Where?",
            "generated_answer": "In Warsaw.", "retrieved_context": ["Warsaw."],
        }], FailingJudgeClient(), retries=0)
        self.assertEqual(result["summary"]["evaluated_examples"], 0)
        self.assertEqual(result["summary"]["skipped_examples"], 1)
        self.assertIn("Judge request failed", result["skipped"][0]["reason"])

    def test_evaluate_keeps_previously_completed_rows_when_resuming(self):
        existing = [{
            "example_id": "done-1", "question": "Where?", "generated_answer": "Warsaw",
            "faithfulness": {"score": 5, "normalized_score": 1.0},
            "answer_relevance": {"score": 4, "normalized_score": 0.75},
        }]
        result = evaluate_pipeline_b([], FakeJudgeClient(), initial_rows=existing)
        self.assertEqual(result["summary"]["evaluated_examples"], 1)
        self.assertEqual(result["summary"]["answer_relevance_mean_1_to_5"], 4)


if __name__ == "__main__":
    unittest.main()
