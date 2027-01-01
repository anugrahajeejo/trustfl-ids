"""Regression tests for Common Crawl + Tranco FastAPI endpoint and Streamlit page."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import main as api_main


class TestCCTrancoIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api_main.app)

    def test_cc_tranco_endpoint_returns_verified_manifest_and_honest_persistence_status(self):
        resp = self.client.get("/api/multi-threat/phishing/cc-tranco")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        self.assertTrue(body["manifest_present"])
        self.assertTrue(body["csv_present"])
        self.assertTrue(body["dataset_present"])

        ds = body["dataset"]
        self.assertEqual(ds["cc_crawl_id"], "CC-MAIN-2026-51")
        self.assertEqual(ds["tranco_list_id"], "Q3JJ4")
        self.assertEqual(ds["legitimate_samples"], 31713)
        self.assertEqual(ds["phishing_samples"], 0)
        self.assertEqual(ds["unique_domains"], 11244)
        self.assertEqual(ds["shards_queried"], 60)
        self.assertEqual(ds["shards_failed"], 0)
        self.assertFalse(ds["within_url_target_range"])
        self.assertTrue(ds["allow_partial"])
        self.assertEqual(ds["duplicate_canonical_keys"], 0)
        self.assertEqual(ds["pdf_urls_found"], 0)

        # Honest persisted-training check (matches actual disk state dynamically)
        pt = body["persisted_training"]
        if pt["status"] == "persisted":
            self.assertTrue(pt["metrics_present"])
            self.assertGreaterEqual(len(pt["metrics_files"]), 1)
        else:
            self.assertFalse(pt["model_present"])
            self.assertFalse(pt["metrics_present"])
            self.assertIn("in-memory", pt["note"].lower())

        # Active model must match /api/multi-threat/summary exactly (single source of truth)
        mt = self.client.get("/api/multi-threat/summary").json()
        self.assertEqual(body["active_phishing_model"], mt["phishing"])

    def test_streamlit_cc_tranco_page_renders_and_scans_without_fabricating_results(self):
        from streamlit.testing.v1 import AppTest

        cc_payload = self.client.get("/api/multi-threat/phishing/cc-tranco").json()
        ov_payload = self.client.get("/api/overview").json()
        mt_payload = self.client.get("/api/multi-threat/summary").json()
        ph_payload = self.client.post("/api/analyze/phishing", json={"url": "https://www.google.com"}).json()

        class _FakeResp:
            def __init__(self, data):
                self._raw = json.dumps(data).encode("utf-8")

            def read(self):
                return self._raw

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=4.0):
            url = req.full_url
            if url.endswith("/api/multi-threat/phishing/cc-tranco"):
                return _FakeResp(cc_payload)
            if url.endswith("/api/overview"):
                return _FakeResp(ov_payload)
            if url.endswith("/api/multi-threat/summary"):
                return _FakeResp(mt_payload)
            if url.endswith("/api/analyze/phishing"):
                return _FakeResp(ph_payload)
            raise RuntimeError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=25)
            at.run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

            # Navigate to Common Crawl + Tranco page
            at.sidebar.radio[0].set_value("Common Crawl + Tranco").run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            self.assertEqual(len(at.error), 0, [e.value for e in at.error])

            subheaders = [s.value for s in at.subheader]
            self.assertIn("1. Dataset Identity & Collection Verification", subheaders)
            self.assertIn("2. URL Structure Diversity & Filtering Summary", subheaders)
            self.assertIn("3. Comparison with Active Source-Balanced Baseline (PhiUSIIL + Kaggle)", subheaders)
            self.assertIn("4. A/B Experiment Results (Baseline vs. Common Crawl + Tranco)", subheaders)
            self.assertIn("Live Phishing URL Scanner (FastAPI /api/analyze/phishing)", subheaders)

            # Confirm persistence status matches actual backend payload
            if cc_payload["persisted_training"]["status"] == "persisted":
                succ_text = " ".join(s.value for s in at.success).lower()
                self.assertIn("persisted common crawl + tranco artifacts found", succ_text)
            else:
                warn_text = " ".join(w.value for w in at.warning).lower()
                self.assertIn("no trained common crawl + tranco model", warn_text)

            # Confirm dataset counts match manifest
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(metric_map.get("Legitimate URLs"), "31,713")
            self.assertEqual(metric_map.get("Phishing URLs"), "0")
            self.assertEqual(metric_map.get("Unique Domains"), "11,244")
            self.assertEqual(metric_map.get("WARC Shards"), "60/300")
            self.assertEqual(metric_map.get("Accuracy"), "81.35%")
            self.assertEqual(metric_map.get("ROC-AUC"), "0.8546")

            # Submit phishing scanner form and verify active model output matches API
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(metric_map.get("Verdict"), ph_payload["verdict"])
            self.assertEqual(metric_map.get("Threshold"), f"{ph_payload['threshold']:.2f}")

    def test_streamlit_cc_tranco_page_handles_api_error_gracefully(self):
        from streamlit.testing.v1 import AppTest

        def _failing_urlopen(req, timeout=4.0):
            raise ConnectionRefusedError("simulated offline backend")

        with patch("urllib.request.urlopen", side_effect=_failing_urlopen):
            at = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=20)
            at.run()
            at.sidebar.radio[0].set_value("Common Crawl + Tranco").run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            self.assertGreaterEqual(len(at.error), 1)
            self.assertIn("Could not load Common Crawl + Tranco metadata", at.error[0].value)


if __name__ == "__main__":
    unittest.main()
