"""Focused tests for FastAPI phishing summary and analyze endpoints."""

import asyncio
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend import main as api_main  # noqa: E402
import phishing_detector as pdt  # noqa: E402


class TestBackendPhishingAPI(unittest.TestCase):
    def setUp(self):
        pdt.clear_model_cache()
        self._saved_env = {
            k: os.environ.get(k)
            for k in ("PHISHING_MODEL_PATH", "PHISHING_METRICS_PATH", "PHISHING_THRESHOLD")
        }
        for k in self._saved_env:
            os.environ.pop(k, None)
        self.client = TestClient(api_main.app)

    def tearDown(self):
        pdt.clear_model_cache()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_multi_threat_summary_exposes_real_phishing_metrics(self):
        resp = self.client.get("/api/multi-threat/summary")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertIn("intrusion_multiclass", body)
        self.assertIn("malware", body)
        ph = body["phishing"]
        self.assertIsNotNone(ph)
        self.assertFalse(ph["is_fallback"])
        self.assertTrue(ph["fallback_available"])
        self.assertEqual(ph["source"], "real_public_dataset")
        self.assertEqual(ph["model_variant"], "source_balanced_regularized_rf")
        self.assertEqual(ph["extractor_version"], "v2_scheme_free")
        self.assertEqual(ph["threshold"], 0.6)
        self.assertEqual(ph["metrics_path"], "results/multi_threat/phishing_real_balanced_metrics.json")
        self.assertIsInstance(ph["roc_auc"], float)
        self.assertIsInstance(ph["fpr"], float)
        self.assertIsInstance(ph["confusion_matrix"], list)
        self.assertEqual(len(ph["confusion_matrix"]), 2)
        self.assertIsInstance(ph["dataset_provenance"], dict)
        self.assertIn("phiusiil", ph["dataset_provenance"])
        self.assertIn("kaggle_malicious_urls", ph["dataset_provenance"])

    def test_multi_threat_summary_fallback_uses_synthetic_metrics(self):
        os.environ["PHISHING_MODEL_PATH"] = str(REPO_ROOT / "models" / "multi_threat" / "missing_real_model.joblib")
        resp = self.client.get("/api/multi-threat/summary")
        self.assertEqual(resp.status_code, 200)
        ph = resp.json()["phishing"]
        self.assertTrue(ph["is_fallback"])
        self.assertEqual(ph["source"], "synthetic_demo_baseline")
        self.assertEqual(ph["threshold"], 0.5)
        self.assertEqual(ph["metrics_path"], "results/multi_threat/phishing_metrics.json")
        self.assertIsNone(ph["roc_auc"])
        self.assertIsNone(ph["fpr"])
        self.assertIsNone(ph["confusion_matrix"])

    def test_analyze_phishing_includes_threshold_and_fallback_status(self):
        # Mock alert broadcasting so tests never mutate local alert store
        mock_alert = AsyncMock(return_value={})
        with patch.object(api_main, "_record_and_broadcast_alert", mock_alert):
            r_legit = self.client.post("/api/analyze/phishing", json={"url": "https://www.google.com"})
            self.assertEqual(r_legit.status_code, 200)
            b1 = r_legit.json()
            self.assertEqual(b1["verdict"], "Legitimate")
            self.assertFalse(b1["is_threat"])
            self.assertEqual(b1["threshold"], 0.6)
            self.assertFalse(b1["is_fallback"])
            self.assertEqual(b1["model_source"], "real_public_dataset")
            self.assertEqual(b1["extractor_version"], "v2_scheme_free")
            mock_alert.assert_not_awaited()

            r_phish = self.client.post(
                "/api/analyze/phishing",
                json={"url": "http://secure-paypal-login.verify-account.tk/login?otp=9812"},
            )
            self.assertEqual(r_phish.status_code, 200)
            b2 = r_phish.json()
            self.assertEqual(b2["verdict"], "Phishing")
            self.assertTrue(b2["is_threat"])
            self.assertEqual(b2["threshold"], 0.6)
            self.assertFalse(b2["is_fallback"])
            mock_alert.assert_awaited_once()
            alert_meta = mock_alert.await_args.args[0]["metadata"]
            self.assertEqual(alert_meta["threshold"], 0.6)
            self.assertFalse(alert_meta["is_fallback"])
            self.assertEqual(alert_meta["model_variant"], "source_balanced_regularized_rf")

    def test_existing_endpoints_preserved(self):
        for ep in ("/api/health", "/api/overview", "/api/dp/summary", "/api/experiments"):
            with self.subTest(endpoint=ep):
                r = self.client.get(ep)
                self.assertEqual(r.status_code, 200)


if __name__ == "__main__":
    unittest.main()
