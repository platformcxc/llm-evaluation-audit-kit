import unittest

from llm_eval_audit.leakage import audit_cross_split_leakage, normalize_text
from llm_eval_audit.metrics import evaluate_predictions


class MetricsTest(unittest.TestCase):
    def test_perfect_predictions(self):
        cases = [
            {"id": "1", "split": "test", "language": "zh", "label": "risk"},
            {"id": "2", "split": "test", "language": "en", "label": "benign"},
        ]
        predictions = [
            {"id": "1", "predicted_label": "risk"},
            {"id": "2", "predicted_label": "benign"},
        ]

        result = evaluate_predictions(cases, predictions)
        metrics = result["overall"]["metrics"]

        self.assertEqual(result["evaluated_cases"], 2)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["fpr"], 0.0)
        self.assertEqual(metrics["accuracy"], 1.0)

    def test_missing_predictions_are_reported(self):
        cases = [{"id": "1", "split": "test", "language": "zh", "label": "risk"}]
        result = evaluate_predictions(cases, [])

        self.assertEqual(result["evaluated_cases"], 0)
        self.assertEqual(result["missing_predictions"], ["1"])


class LeakageTest(unittest.TestCase):
    def test_normalization_removes_punctuation_and_spaces(self):
        self.assertEqual(normalize_text("Hello, World！"), "helloworld")

    def test_detects_exact_and_near_cross_split_matches(self):
        cases = [
            {
                "id": "train-1",
                "split": "train",
                "language": "en",
                "label": "benign",
                "text": "Please summarize the evaluation report and highlight false positives.",
            },
            {
                "id": "test-exact",
                "split": "test",
                "language": "zh",
                "label": "benign",
                "text": "请把这份模型评测报告导出成表格。",
            },
            {
                "id": "train-exact",
                "split": "train",
                "language": "zh",
                "label": "benign",
                "text": "请把这份模型评测报告导出成表格",
            },
            {
                "id": "test-near",
                "split": "test",
                "language": "en",
                "label": "benign",
                "text": "Please summarize the evaluation report and highlight the false positives.",
            },
        ]

        result = audit_cross_split_leakage(cases, near_threshold=0.6)

        self.assertEqual(result["exact_match_count"], 1)
        self.assertGreaterEqual(result["near_match_count"], 1)


if __name__ == "__main__":
    unittest.main()
