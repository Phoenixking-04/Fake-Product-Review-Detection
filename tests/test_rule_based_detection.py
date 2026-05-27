"""Unit tests for rule-based fraud detection."""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.rule_based_detection import RuleBasedDetector


class TestRuleBasedDetector(unittest.TestCase):
    def setUp(self):
        self.detector = RuleBasedDetector()

    def test_preprocess_text_normalizes_punctuation(self):
        processed = self.detector.preprocess_text("That's a BAD product!!!")
        self.assertNotIn("!", processed)
        self.assertIn("that is", processed)

    def test_dual_sentiment_high_rating_negative_text(self):
        is_violation, message = self.detector.check_dual_sentiment(
            "Terrible awful worst product ever, complete waste of money.",
            star_rating=5,
        )
        self.assertTrue(is_violation)
        self.assertIsNotNone(message)

    def test_dual_sentiment_consistent_review(self):
        is_violation, _ = self.detector.check_dual_sentiment(
            "Great product, love it, works perfectly.",
            star_rating=5,
        )
        self.assertFalse(is_violation)

    def test_short_meaningless_review(self):
        is_violation, message = self.detector.check_short_meaningless("ok")
        self.assertTrue(is_violation)
        self.assertIn("short", message.lower())

    def test_analyze_review_returns_expected_shape(self):
        result = self.detector.analyze_review(
            review_text="Great product, works perfectly and arrived quickly.",
            star_rating=5,
            product_title="Sample Product",
            comparison_reviews=[],
        )
        self.assertIn("violations", result)
        self.assertIn("violation_count", result)
        self.assertIn("rule_suspicion_score", result)
        self.assertIn("is_suspicious_by_rules", result)
        self.assertIsInstance(result["violations"], list)


if __name__ == "__main__":
    unittest.main()
