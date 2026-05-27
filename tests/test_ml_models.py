"""Unit tests for ML model preprocessing and training helpers."""

import os
import sys
import unittest

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.ml_models import FraudDetectionEnsemble


class TestAsFloat(unittest.TestCase):
    def test_bool_values(self):
        self.assertEqual(FraudDetectionEnsemble._as_float(True), 1.0)
        self.assertEqual(FraudDetectionEnsemble._as_float(False), 0.0)

    def test_yn_strings(self):
        self.assertEqual(FraudDetectionEnsemble._as_float("Y"), 1.0)
        self.assertEqual(FraudDetectionEnsemble._as_float("n"), 0.0)
        self.assertEqual(FraudDetectionEnsemble._as_float("yes"), 1.0)
        self.assertEqual(FraudDetectionEnsemble._as_float("NO"), 0.0)

    def test_numeric_values(self):
        self.assertEqual(FraudDetectionEnsemble._as_float(4), 4.0)
        self.assertEqual(FraudDetectionEnsemble._as_float("3.5"), 3.5)

    def test_invalid_values_use_default(self):
        self.assertEqual(FraudDetectionEnsemble._as_float("invalid", default=2.0), 2.0)
        self.assertEqual(FraudDetectionEnsemble._as_float(None, default=1.0), 1.0)


class TestProcessBatch(unittest.TestCase):
    def setUp(self):
        self.ensemble = FraudDetectionEnsemble()

    def _sample_review(self, **overrides):
        review = {
            "review_text": "This product is absolutely terrible and broke immediately.",
            "review_headline": "Waste of money",
            "star_rating": 1,
            "verified_purchase": "Y",
            "vine_reviewer": "N",
            "helpful_votes": "2",
            "total_votes": "5",
            "helpfulness_ratio": "0.4",
            "is_suspicious": True,
        }
        review.update(overrides)
        return review

    def test_process_batch_parses_yn_fields(self):
        texts, labels, numerical = self.ensemble._process_batch([self._sample_review()])
        self.assertEqual(len(texts), 1)
        self.assertEqual(labels, [1])
        self.assertEqual(len(numerical), 1)
        self.assertEqual(numerical[0][1], 1.0)  # verified_purchase
        self.assertEqual(numerical[0][2], 0.0)  # vine_reviewer

    def test_process_batch_legitimate_label(self):
        review = self._sample_review(is_suspicious=False)
        _, labels, _ = self.ensemble._process_batch([review])
        self.assertEqual(labels, [0])


class TestMinimalTraining(unittest.TestCase):
    def test_train_ensemble_on_small_sample(self):
        ensemble = FraudDetectionEnsemble()
        reviews = []
        for i in range(20):
            suspicious = i % 2 == 0  # balanced classes for stratified split
            reviews.append(
                {
                    "review_text": (
                        "Terrible quality, broke on day one and customer support ignored me."
                        if suspicious
                        else "Solid product, works as expected and arrived on time."
                    ),
                    "review_headline": "Bad buy" if suspicious else "Good value",
                    "star_rating": 1 if suspicious else 5,
                    "verified_purchase": "Y" if i % 2 == 0 else "N",
                    "vine_reviewer": "N",
                    "helpful_votes": i,
                    "total_votes": max(i, 1),
                    "helpfulness_ratio": 0.5,
                    "is_suspicious": suspicious,
                }
            )

        success = ensemble.train_ensemble(reviews)
        self.assertTrue(success)
        self.assertGreater(len(ensemble.models), 0)
        self.assertIsNotNone(ensemble.vectorizer)

        result = ensemble.predict_fraud(
            review_text="This item failed immediately and feels like a scam.",
            review_headline="Do not buy",
            star_rating=1,
            verified_purchase="Y",
            vine_reviewer="N",
        )
        self.assertNotIn("error", result)
        self.assertIn("fraud_probability", result)


if __name__ == "__main__":
    unittest.main()
