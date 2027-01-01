"""Focused tests for real phishing model loading, caching, threshold, and synthetic fallback."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTI_DIR = REPO_ROOT / "src" / "multi_threat"
if str(MULTI_DIR) not in sys.path:
    sys.path.insert(0, str(MULTI_DIR))

import phishing_detector as pdt  # noqa: E402
import url_features as uf  # noqa: E402


class _StubModel:
    def __init__(self, prob: float):
        self._prob = float(prob)

    def predict_proba(self, X):
        return np.array([[1.0 - self._prob, self._prob]], dtype=np.float64)


class TestPhishingDetectorLoading(unittest.TestCase):
    def setUp(self):
        pdt.clear_model_cache()
        self._saved_env = {
            k: os.environ.get(k)
            for k in ("PHISHING_MODEL_PATH", "PHISHING_METRICS_PATH", "PHISHING_THRESHOLD")
        }
        for k in self._saved_env:
            os.environ.pop(k, None)

    def tearDown(self):
        pdt.clear_model_cache()
        for k, v in self._saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_real_balanced_model_loads_with_v2_and_threshold_060(self):
        self.assertTrue(pdt.REAL_MODEL_PATH.exists(), "Expected phishing_rf_real_balanced.joblib on disk")
        info = pdt.get_active_model_info()
        self.assertFalse(info["is_fallback"])
        self.assertEqual(info["source"], "real_public_dataset")
        self.assertEqual(info["model_variant"], "source_balanced_regularized_rf")
        self.assertEqual(info["extractor_version"], "v2_scheme_free")
        self.assertEqual(info["threshold"], 0.6)
        self.assertEqual(info["model_path"], "models/multi_threat/phishing_rf_real_balanced.joblib")
        self.assertIsNotNone(info["dataset_provenance"])

        res = pdt.predict_url("https://www.google.com")
        self.assertFalse(res["is_fallback"])
        self.assertEqual(res["model_source"], "real_public_dataset")
        self.assertEqual(res["extractor_version"], "v2_scheme_free")
        self.assertEqual(res["threshold"], 0.6)
        self.assertEqual(res["features"], uf.extract_url_features("https://www.google.com"))

    def test_real_model_malformed_port_and_advisory_http_indicator(self):
        res = pdt.predict_url("http://example.com:abc/login")
        self.assertFalse(res["is_fallback"])
        self.assertEqual(res["verdict"], "Legitimate")  # earlier verified prob ~0.5734 < 0.60
        self.assertFalse(res["is_threat"])
        self.assertEqual(res["threshold"], 0.6)
        self.assertIn(
            "Unencrypted HTTP scheme (advisory only; not used by ML model)",
            res["indicators"],
        )

    def test_in_memory_cache_avoids_reloading_per_request(self):
        with patch.object(pdt.joblib, "load", wraps=joblib.load) as mock_load:
            pdt.predict_url("https://www.google.com")
            pdt.predict_url("http://secure-paypal-login.verify-account.tk/login?otp=9812")
            pdt.predict_url("https://www.gov.uk/browse/benefits")
            self.assertEqual(mock_load.call_count, 1)

    def test_threshold_boundary_and_env_override(self):
        stub_bundle = {
            "model": _StubModel(0.57),
            "feature_names": uf.MODEL_FEATURE_NAMES,
            "extractor_version": "v2_scheme_free",
            "threshold": 0.60,
            "source": "real_public_dataset",
            "model_variant": "source_balanced_regularized_rf",
        }
        with patch.object(pdt, "_load_active_model", return_value=(stub_bundle, pdt.REAL_MODEL_PATH, False)):
            r060 = pdt.predict_url("https://example.com")
            self.assertEqual(r060["verdict"], "Legitimate")
            self.assertFalse(r060["is_threat"])
            self.assertEqual(r060["confidence"], 0.43)
            self.assertEqual(r060["severity"], "info")
            self.assertEqual(r060["threshold"], 0.6)

            os.environ["PHISHING_THRESHOLD"] = "0.50"
            r050 = pdt.predict_url("https://example.com")
            self.assertEqual(r050["verdict"], "Phishing")
            self.assertTrue(r050["is_threat"])
            self.assertEqual(r050["confidence"], 0.57)
            self.assertEqual(r050["severity"], "warning")
            self.assertEqual(r050["threshold"], 0.5)

            os.environ["PHISHING_THRESHOLD"] = "1.5"
            with self.assertRaises(ValueError):
                pdt.predict_url("https://example.com")

            os.environ["PHISHING_THRESHOLD"] = "not-a-float"
            with self.assertRaises(ValueError):
                pdt.predict_url("https://example.com")

    def test_automatic_fallback_when_real_model_missing_preserves_legacy_behavior(self):
        self.assertTrue(pdt.MODEL_PATH.exists(), "Expected synthetic fallback phishing_rf.joblib on disk")
        os.environ["PHISHING_MODEL_PATH"] = str(REPO_ROOT / "models" / "multi_threat" / "does_not_exist.joblib")

        test_url = "http://secure-paypal-login.verify-account.tk/login?otp=9812"
        info = pdt.get_active_model_info()
        self.assertTrue(info["is_fallback"])
        self.assertEqual(info["source"], "synthetic_demo_baseline")
        self.assertEqual(info["extractor_version"], "legacy_v1")
        self.assertEqual(info["threshold"], 0.5)

        res = pdt.predict_url(test_url)
        self.assertTrue(res["is_fallback"])
        self.assertEqual(res["model_source"], "synthetic_demo_baseline")
        self.assertEqual(res["extractor_version"], "legacy_v1")
        self.assertEqual(res["threshold"], 0.5)
        self.assertIn("Unencrypted HTTP scheme", res["indicators"])
        self.assertNotIn("advisory only", " ".join(res["indicators"]))

        # Verify exact parity with direct legacy feature extraction + synthetic bundle
        legacy_bundle = joblib.load(pdt.MODEL_PATH)
        legacy_feats = pdt.extract_url_features(test_url)
        vec = np.array([[legacy_feats[k] for k in legacy_bundle["feature_names"]]], dtype=np.float32)
        legacy_prob = float(legacy_bundle["model"].predict_proba(vec)[0][1])
        self.assertEqual(res["features"], legacy_feats)
        self.assertEqual(res["risk_score"], round(legacy_prob, 4))
        self.assertEqual(res["is_threat"], bool(legacy_prob >= 0.5))

    def test_automatic_fallback_when_real_model_corrupt(self):
        with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tf:
            tf.write(b"not-a-valid-joblib-pickle")
            corrupt_path = Path(tf.name)
        try:
            os.environ["PHISHING_MODEL_PATH"] = str(corrupt_path)
            res = pdt.predict_url("https://www.google.com")
            self.assertTrue(res["is_fallback"])
            self.assertEqual(res["model_source"], "synthetic_demo_baseline")
            self.assertEqual(res["extractor_version"], "legacy_v1")
            self.assertEqual(res["threshold"], 0.5)
        finally:
            corrupt_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
