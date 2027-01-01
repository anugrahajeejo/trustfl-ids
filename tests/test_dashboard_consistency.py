"""Tests for backend API metadata enrichment and React/Streamlit dashboard consistency."""

import ast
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


class TestBackendMetadataConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(api_main.app)

    def test_multi_threat_summary_separates_multiclass_and_binary_metadata(self):
        resp = self.client.get("/api/multi-threat/summary")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()

        mc = body["intrusion_multiclass"]
        self.assertEqual(set(mc.keys()), {"nslkdd", "unsw_nb15", "cicids2017"})

        for key, item in mc.items():
            self.assertEqual(item["task_type"], "multiclass", key)
            self.assertEqual(item["averaging"], "macro", key)
            self.assertEqual(item["model_type"], "centralized_mlp", key)
            self.assertEqual(item["source_file"], "results/multi_threat/summary.json", key)
            self.assertIsNotNone(item["binary_normal_fpr"], key)
            self.assertIsNotNone(item["binary_attack_recall"], key)
            self.assertTrue(len(item["per_class"]) == item["num_classes"], key)
            self.assertTrue(len(item["evaluation_warnings"]) >= 1, key)

        # Verify exact binary Normal/Benign FPR from saved confusion matrices / OvR counts
        self.assertAlmostEqual(mc["nslkdd"]["binary_normal_fpr"], 662 / 9711, places=9)
        self.assertAlmostEqual(mc["unsw_nb15"]["binary_normal_fpr"], 15272 / 37000, places=9)
        self.assertAlmostEqual(mc["cicids2017"]["binary_normal_fpr"], 480 / 6000, places=9)

        # CIC-IDS2017 missing source CSV, null CM, and pre-split median leakage disclosures
        cic = mc["cicids2017"]
        self.assertFalse(cic["source_data_present"])
        self.assertFalse(cic["confusion_matrix_available"])
        self.assertIsNone(cic["confusion_matrix"])
        cic_warn_text = " ".join(cic["evaluation_warnings"]).lower()
        self.assertIn("missing", cic_warn_text)
        self.assertIn("leakage", cic_warn_text)
        self.assertIn("before train_test_split", cic_warn_text)

        # Phishing binary metadata
        ph = body["phishing"]
        self.assertEqual(ph["task_type"], "binary")
        self.assertEqual(ph["averaging"], "binary")
        self.assertEqual(ph["model_type"], "centralized_rf")
        self.assertFalse(ph["is_fallback"])
        self.assertEqual(ph["threshold"], 0.6)
        self.assertEqual(ph["threshold_status"], "provisional")
        self.assertIsNotNone(ph["roc_auc"])
        self.assertIsNotNone(ph["fpr"])
        self.assertIsInstance(ph["dataset_provenance"], dict)

        # Malware synthetic demo metadata (fpr must stay None, never 0)
        mal = body["malware"]
        self.assertEqual(mal["task_type"], "binary")
        self.assertEqual(mal["averaging"], "binary")
        self.assertTrue(mal["is_synthetic"])
        self.assertEqual(mal["source"], "synthetic_demo_baseline")
        self.assertIsNone(mal["fpr"])

    def test_experiments_expose_binary_task_averaging_and_fpr(self):
        resp = self.client.get("/api/experiments")
        self.assertEqual(resp.status_code, 200)
        exps = resp.json()["experiments"]
        self.assertGreater(len(exps), 0)

        for e in exps:
            self.assertEqual(e["task_type"], "binary")
            self.assertEqual(e["averaging"], "binary")
            self.assertIn(e["model_type"], {"centralized_mlp", "centralized_rf", "federated_mlp"})

        # TrustFL v2 runs with 2x2 confusion matrix should expose computed binary FPR
        tfl_with_cm = [e for e in exps if e.get("group") == "trustfl_v2" and e["test_metrics"].get("confusion_matrix")]
        self.assertGreater(len(tfl_with_cm), 0)
        self.assertTrue(all(isinstance(e["test_metrics"]["fpr"], float) for e in tfl_with_cm))


class TestReactDashboardConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app_jsx = (ROOT / "frontend" / "src" / "App.jsx").read_text(encoding="utf-8")

    def test_binary_and_multiclass_tables_are_separated(self):
        self.assertIn("1. Multiclass IDS Models (Centralized MLPs — Macro Averaging)", self.app_jsx)
        self.assertIn("2. Binary Multi-Threat Detectors (Binary Metrics — Not Macro)", self.app_jsx)
        self.assertIn("Normal/Benign FPR (Binary)", self.app_jsx)
        self.assertIn("Per-Class Metrics & Reproducibility Warnings", self.app_jsx)
        self.assertIn("Source CSV Missing / Leakage", self.app_jsx)
        self.assertIn("Demo model: synthetic data", self.app_jsx)

        # Ensure phishing/malware rows sit in section 2, after binary table header (not Macro F1 table)
        idx_macro_table = self.app_jsx.index("1. Multiclass IDS Models")
        idx_binary_table = self.app_jsx.index("2. Binary Multi-Threat Detectors")
        idx_phish_row = self.app_jsx.index("Phishing URL Detector")
        idx_malware_row = self.app_jsx.index("Malware Telemetry Detector")
        self.assertLess(idx_macro_table, idx_binary_table)
        self.assertLess(idx_binary_table, idx_phish_row)
        self.assertLess(idx_binary_table, idx_malware_row)

        # Ensure no hardcoded phishing headline metric strings
        self.assertNotIn("81.35%", self.app_jsx)
        self.assertNotIn("63.38%", self.app_jsx)
        self.assertNotIn("0.8546", self.app_jsx)

    def test_all_five_tabs_preserved(self):
        for label in ("Overview", "FL & Trust Analytics", "Real-Time Alerts", "Multi-Threat Scanner", "TLS, DP & Reports"):
            self.assertIn(label, self.app_jsx)

    def test_chart_removes_truncation_and_silent_zero_fallback(self):
        charts_jsx = (ROOT / "frontend" / "src" / "Charts.jsx").read_text(encoding="utf-8")
        self.assertNotIn("items.slice(0, 12)", charts_jsx)
        self.assertNotIn("?? 0", charts_jsx)
        self.assertNotIn('.replace(/_tls|_trust_isolate|_dp/g, "")', charts_jsx)
        self.assertIn("unsw_nb15", charts_jsx)
        self.assertIn("nslkdd", charts_jsx)
        self.assertIn("cicids2017", charts_jsx)
        self.assertIn("Missing / N/A (not plotted as 0%)", charts_jsx)
        self.assertIn("Common Crawl + Tranco Legitimate URL Collection", self.app_jsx)
        self.assertIn("All Experiment Types", self.app_jsx)
        self.assertIn("All 3 Datasets", self.app_jsx)

    def test_backend_normalizes_all_ids_dataset_keys(self):
        exps = self.client.get("/api/experiments").json()["experiments"] if hasattr(self, "client") else TestClient(api_main.app).get("/api/experiments").json()["experiments"]
        ds_keys = {e["dataset"] for e in exps}
        self.assertEqual(ds_keys, {"nslkdd", "cicids2017", "unsw_nb15"})
        # All 3 datasets must appear in TrustFL v2
        tfl_ds = {e["dataset"] for e in exps if e["group"] == "trustfl_v2"}
        self.assertEqual(tfl_ds, {"nslkdd", "cicids2017", "unsw_nb15"})


class TestStreamlitDashboardConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dashboard_path = ROOT / "dashboard.py"
        cls.source = cls.dashboard_path.read_text(encoding="utf-8")

    def test_syntax_and_stale_claims_removed(self):
        ast.parse(self.source)
        self.assertNotIn("Trust-based aggregation is under development", self.source)
        self.assertNotIn("Formal differential privacy", self.source.split("Implemented")[0])
        self.assertNotIn('"Status": "Not implemented in the confirmed workflow"', self.source)
        self.assertNotIn('"Status": "Pending implementation"', self.source)
        self.assertIn("/api/multi-threat/summary", self.source)
        self.assertIn("/api/analyze/phishing", self.source)
        self.assertIn("Multi-Threat & Phishing Scanner", self.source)

    def test_compute_binary_fpr_helper(self):
        # Extract compute_binary_fpr safely via AST exec in isolated namespace
        tree = ast.parse(self.source)
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "compute_binary_fpr")
        ns = {}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "dashboard.py", "exec"), ns)
        fn = ns["compute_binary_fpr"]
        self.assertAlmostEqual(fn({"confusion_matrix": [[900, 100], [50, 950]]}), 0.1)
        self.assertIsNone(fn({"confusion_matrix": [[0, 0], [0, 0]]}))
        self.assertIsNone(fn({}))
        self.assertIsNone(fn({"confusion_matrix": [[1, 2, 3], [4, 5, 6], [7, 8, 9]]}))

    def test_streamlit_apptest_renders_all_key_pages_with_live_api_payloads(self):
        from streamlit.testing.v1 import AppTest

        client = TestClient(api_main.app)
        mt_payload = client.get("/api/multi-threat/summary").json()
        ov_payload = client.get("/api/overview").json()
        ex_payload = client.get("/api/experiments").json()
        ph_payload = client.post("/api/analyze/phishing", json={"url": "https://www.google.com"}).json()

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
            if url.endswith("/api/multi-threat/summary"):
                return _FakeResp(mt_payload)
            if url.endswith("/api/overview"):
                return _FakeResp(ov_payload)
            if url.endswith("/api/experiments"):
                return _FakeResp(ex_payload)
            if url.endswith("/api/analyze/phishing"):
                return _FakeResp(ph_payload)
            raise RuntimeError(f"Unexpected URL: {url}")

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            at = AppTest.from_file(str(self.dashboard_path), default_timeout=20)
            at.run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])

            # Navigate to Multi-Threat & Phishing Scanner
            at.sidebar.radio[0].set_value("Multi-Threat & Phishing Scanner").run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            subheaders = [s.value for s in at.subheader]
            self.assertIn("1. Multiclass IDS Models (Centralized MLPs — Macro Averaging)", subheaders)
            self.assertIn("2. Binary Multi-Threat Detectors (Binary Metrics — Not Macro)", subheaders)
            self.assertIn("Phishing Detection Model Details", subheaders)
            self.assertIn("Live Phishing URL Scanner (FastAPI /api/analyze/phishing)", subheaders)

            # Submit the phishing scan form (defaults to https://www.google.com)
            at.button[0].click().run()
            self.assertEqual(len(at.exception), 0, [e.value for e in at.exception])
            metric_map = {m.label: m.value for m in at.metric}
            self.assertEqual(metric_map.get("Verdict"), ph_payload["verdict"])
            self.assertEqual(metric_map.get("Threshold"), f"{ph_payload['threshold']:.2f}")

            # Verify Trust-Based Aggregation and Files & Implementation Status render cleanly
            for target_page in (
                "NSL-KDD Experiments",
                "CIC-IDS2017 Experiments",
                "UNSW-NB15 Experiments",
                "IID vs Non-IID",
                "Trust-Based Aggregation",
                "Training Histories",
                "Files and Implementation Status",
            ):
                at.sidebar.radio[0].set_value(target_page).run()
                self.assertEqual(len(at.exception), 0, f"{target_page}: {[e.value for e in at.exception]}")


if __name__ == "__main__":
    unittest.main()
