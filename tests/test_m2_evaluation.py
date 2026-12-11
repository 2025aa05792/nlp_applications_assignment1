"""Unit tests for Member 2 from-scratch evaluation metrics and plotting."""

from pathlib import Path
import unittest

from src.evaluation import (
    compute_average_precision,
    compute_map,
    compute_mrr,
    compute_recall_at_k,
    compute_token_f1,
    is_relevant_span,
    plot_recall_at_k,
)


class TestM2Evaluation(unittest.TestCase):
    def test_token_f1_and_relevance(self) -> None:
        self.assertEqual(compute_token_f1("The Eiffel Tower", "eiffel tower"), 1.0)
        self.assertTrue(is_relevant_span("in Paris, France", ["Paris, France"], f1_threshold=0.5))
        self.assertFalse(is_relevant_span("London", ["Paris, France"], f1_threshold=0.5))
        self.assertTrue(is_relevant_span("CANNOTANSWER", ["CANNOTANSWER"]))

    def test_recall_at_k(self) -> None:
        rels = [
            [1, 0, 0, 0],  # hit at 1
            [0, 1, 0, 0],  # hit at 2
            [0, 0, 0, 1],  # hit at 4
            [0, 0, 0, 0],  # miss
        ]
        self.assertAlmostEqual(compute_recall_at_k(rels, k=1), 0.25)
        self.assertAlmostEqual(compute_recall_at_k(rels, k=2), 0.50)
        self.assertAlmostEqual(compute_recall_at_k(rels, k=3), 0.50)
        self.assertAlmostEqual(compute_recall_at_k(rels, k=4), 0.75)

    def test_mrr(self) -> None:
        rels = [
            [1, 0, 0],  # 1/1 = 1.0
            [0, 1, 0],  # 1/2 = 0.5
            [0, 0, 0],  # 0.0
        ]
        self.assertAlmostEqual(compute_mrr(rels, max_k=3), 0.5)

    def test_map(self) -> None:
        # Query 1: relevant at rank 1 and 3 -> (1/1 + 2/3) / 2 = 5/6
        # Query 2: relevant at rank 2 -> (1/2) / 1 = 0.5
        rels = [
            [1, 0, 1],
            [0, 1, 0],
        ]
        self.assertAlmostEqual(compute_average_precision(rels[0], max_k=3), 5.0 / 6.0)
        self.assertAlmostEqual(compute_map(rels, max_k=3), (5.0 / 6.0 + 0.5) / 2.0)

    def test_plot_creation(self) -> None:
        tmp_plot = Path("outputs/_test_recall_curve.png")
        try:
            recall_dict = {k: round(0.3 + 0.05 * k, 2) for k in range(1, 11)}
            out = plot_recall_at_k(recall_dict, mrr=0.45, map_score=0.41, output_path=tmp_plot)
            self.assertTrue(out.exists())
            self.assertGreater(out.stat().st_size, 0)
        finally:
            if tmp_plot.exists():
                tmp_plot.unlink()


if __name__ == "__main__":
    unittest.main()