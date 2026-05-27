"""Unit tests for Flask routes (with app initialization mocked)."""

import importlib
import json
import os
import sys
import unittest
from unittest.mock import MagicMock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Prevent full dataset/model training during import.
os.environ["FRAUD_SKIP_INIT"] = "1"
application_module = importlib.import_module("app.app")
from app import app as flask_app


class TestFlaskRoutes(unittest.TestCase):
    def setUp(self):
        self.client = flask_app.test_client()
        flask_app.config["TESTING"] = True
        self._original_ml_ensemble = application_module.ml_ensemble
        self._original_rule_detector = application_module.rule_detector

    def tearDown(self):
        application_module.ml_ensemble = self._original_ml_ensemble
        application_module.rule_detector = self._original_rule_detector

    def test_health_endpoint(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("status", payload)
        self.assertIn("data_loaded", payload)

    def test_index_page(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)

    def test_api_analyze_requires_body(self):
        application_module.ml_ensemble = MagicMock()
        response = self.client.post("/api/analyze", json={})
        self.assertEqual(response.status_code, 400)
        payload = response.get_json()
        self.assertIn("error", payload)

    def test_api_analyze_requires_minimum_fields(self):
        application_module.ml_ensemble = MagicMock()
        response = self.client.post(
            "/api/analyze",
            data=json.dumps({"review_text": "short"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)

    def test_api_analyze_returns_503_when_models_unavailable(self):
        application_module.ml_ensemble = None
        response = self.client.post(
            "/api/analyze",
            json={
                "review_text": "This product failed immediately after opening the package.",
                "customer_id": "cust_001",
                "product_id": "prod_001",
                "star_rating": 1,
            },
        )
        self.assertEqual(response.status_code, 503)
        self.assertIn("error", response.get_json())

    def test_api_analyze_success_with_mocked_models(self):
        mock_ml_ensemble = MagicMock()
        mock_rule_detector = MagicMock()
        application_module.ml_ensemble = mock_ml_ensemble
        application_module.rule_detector = mock_rule_detector

        mock_ml_ensemble.predict_fraud.return_value = {
            "fraud_probability": 0.8,
            "model_predictions": {"xgboost": 0.8, "random_forest": 0.7},
            "best_model": "XGBoost",
        }
        mock_ml_ensemble.results = {
            "xgboost": {"name": "XGBoost"},
            "random_forest": {"name": "Random Forest"},
        }
        mock_rule_detector.analyze_review.return_value = {
            "violations": [],
            "violation_count": 0,
            "rule_suspicion_score": 0.1,
            "is_suspicious_by_rules": False,
        }

        response = self.client.post(
            "/api/analyze",
            json={
                "review_text": "This product failed immediately after opening the package.",
                "customer_id": "cust_001",
                "product_id": "prod_001",
                "star_rating": 1,
                "review_headline": "Broken on arrival",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.get_json()
        self.assertIn("fraud_score", payload)
        self.assertIn("is_suspicious", payload)
        self.assertIn("classification", payload)


if __name__ == "__main__":
    unittest.main()
