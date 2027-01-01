"""Offline unit tests for src/multi_threat/collect_cc_tranco.py (no network, no datasets touched)."""

from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
MULTI_DIR = REPO_ROOT / "src" / "multi_threat"
if str(MULTI_DIR) not in sys.path:
    sys.path.insert(0, str(MULTI_DIR))

import collect_cc_tranco as cct  # noqa: E402


class _FakeConn:
    """Minimal DuckDB-like stub to test _load_httpfs fallback logic offline."""

    def __init__(self, fail_first_load: bool):
        self.fail_first_load = fail_first_load
        self.commands: list[str] = []

    def execute(self, sql: str):
        self.commands.append(sql)
        if sql.strip() == "LOAD httpfs;" and self.fail_first_load:
            self.fail_first_load = False
            raise RuntimeError("Extension not installed")


class TestCollectCCTranco(unittest.TestCase):
    def test_multi_segment_blocked_domain_matching(self):
        cases = [
            ("google.com", "sites.google.com"),
            ("google.com", "drive.google.com"),
            ("google.com", "docs.google.com"),
            ("amazonaws.com", "s3.amazonaws.com"),
            ("amazonaws.com.cn", "honeywell-cn-prd.elb.amazonaws.com.cn"),
            ("elasticbeanstalk.com", "my-app.us-east-1.elasticbeanstalk.com"),
            ("azureedge.net", "contoso.azureedge.net"),
            ("azurestaticapps.net", "proud-sky.azurestaticapps.net"),
            ("run.app", "demo-service-xyz.a.run.app"),
            ("cloudfunctions.net", "us-central1-proj.cloudfunctions.net"),
            ("workers.dev", "my-worker.user.workers.dev"),
            ("dbankcloud.cn", "selfhelp.platform.dbankcloud.cn"),
            ("blogspot.co.uk", "myblog.blogspot.co.uk"),
            ("githubusercontent.com", "raw.githubusercontent.com"),
        ]
        for reg_dom, host in cases:
            with self.subTest(reg_dom=reg_dom, host=host):
                self.assertTrue(cct._is_blocked_domain(reg_dom, host))

    def test_legitimate_custom_domains_not_blocked(self):
        safe_cases = [
            ("bbc.co.uk", "www.bbc.co.uk"),
            ("google.com", "www.google.com"),
            ("microsoft.com", "learn.microsoft.com"),
            ("github.com", "github.com"),
            ("wikipedia.org", "en.wikipedia.org"),
            ("shopify.com", "www.shopify.com"),
            ("wix.com", "www.wix.com"),
            ("webflow.com", "webflow.com"),
            ("notion.so", "www.notion.so"),
            ("fastly.net", "cdn.fastly.net"),
            ("myblogspot.com", "www.myblogspot.com"),
            ("amazonaws-news.com", "www.amazonaws-news.com"),
        ]
        for reg_dom, host in safe_cases:
            with self.subTest(reg_dom=reg_dom, host=host):
                self.assertFalse(cct._is_blocked_domain(reg_dom, host))

    def test_private_suffix_filtering(self):
        allowed = {"example.com", "custom-app.io"}
        base_counters = lambda: {
            "drop_length": 0,
            "drop_whitespace_or_control": 0,
            "drop_bad_scheme": 0,
            "drop_invalid_or_ip_host": 0,
            "drop_private_suffix": 0,
            "drop_domain_mismatch_or_unranked": 0,
            "drop_blocked_domain": 0,
            "drop_existing_malicious_domain": 0,
            "drop_non_html_extension": 0,
            "drop_excluded_path_prefix": 0,
            "drop_too_many_query_params": 0,
            "drop_sensitive_query": 0,
            "drop_duplicate_existing_dataset": 0,
        }

        # Private suffix differs from registry suffix -> dropped when exclude_private_suffix=True
        c1 = base_counters()
        res1 = cct._validate_candidate_row(
            "https://tenant.custom-app.io/page",
            "custom-app.io",
            allowed,
            set(),
            set(),
            c1,
            private_suffix="custom-app.io",
            registry_suffix="io",
            exclude_private_suffix=True,
        )
        self.assertIsNone(res1)
        self.assertEqual(c1["drop_private_suffix"], 1)

        # Same row allowed when exclude_private_suffix=False
        c2 = base_counters()
        res2 = cct._validate_candidate_row(
            "https://tenant.custom-app.io/page",
            "custom-app.io",
            allowed,
            set(),
            set(),
            c2,
            private_suffix="custom-app.io",
            registry_suffix="io",
            exclude_private_suffix=False,
        )
        self.assertIsNotNone(res2)
        self.assertEqual(c2["drop_private_suffix"], 0)

        # Normal Common Crawl rows where private_suffix == registry_suffix (e.g. 'com' == 'com', 'co.uk' == 'co.uk') MUST pass
        for priv, reg in (("com", "com"), ("COM", "com"), (None, "com"), ("", "com"), ("   ", None)):
            c3 = base_counters()
            res3 = cct._validate_candidate_row(
                "https://www.example.com/about",
                "example.com",
                allowed,
                set(),
                set(),
                c3,
                private_suffix=priv,
                registry_suffix=reg,
                exclude_private_suffix=True,
            )
            self.assertIsNotNone(res3)
            self.assertEqual(c3["drop_private_suffix"], 0)

    def test_blocked_multi_segment_host_rejected_in_row_validator(self):
        allowed = {"google.com"}
        counters = {k: 0 for k in (
            "drop_length", "drop_whitespace_or_control", "drop_bad_scheme",
            "drop_invalid_or_ip_host", "drop_private_suffix", "drop_domain_mismatch_or_unranked",
            "drop_blocked_domain", "drop_existing_malicious_domain", "drop_non_html_extension",
            "drop_excluded_path_prefix", "drop_too_many_query_params", "drop_sensitive_query",
            "drop_duplicate_existing_dataset",
        )}
        blocked = cct._validate_candidate_row(
            "https://sites.google.com/view/demo", "google.com", allowed, set(), set(), counters
        )
        self.assertIsNone(blocked)
        self.assertEqual(counters["drop_blocked_domain"], 1)

        ok = cct._validate_candidate_row(
            "https://www.google.com/about", "google.com", allowed, set(), set(), counters
        )
        self.assertIsNotNone(ok)

    def test_httpfs_load_before_install(self):
        cached = _FakeConn(fail_first_load=False)
        cct._load_httpfs(cached)
        self.assertEqual(cached.commands, ["LOAD httpfs;"])

        missing = _FakeConn(fail_first_load=True)
        cct._load_httpfs(missing)
        self.assertEqual(missing.commands, ["LOAD httpfs;", "INSTALL httpfs; LOAD httpfs;"])

    def test_deterministic_and_even_shard_selection(self):
        shards = [f"part-{i:05d}.parquet" for i in range(300)]

        # Midpoint determinism & no extremes
        m1 = cct._choose_strided_shards(shards, 30, mode="midpoint", seed=42)
        m2 = cct._choose_strided_shards(shards, 30, mode="midpoint", seed=99)
        self.assertEqual(m1, m2)
        self.assertEqual(len(m1), 30)
        self.assertEqual(len(set(m1)), 30)
        self.assertNotIn("part-00000.parquet", m1)
        self.assertNotIn("part-00299.parquet", m1)

        # Verify 1 shard inside every 10-shard bin
        indices = [int(p.split("-")[1].split(".")[0]) for p in m1]
        for b in range(30):
            self.assertTrue(b * 10 <= indices[b] < (b + 1) * 10)

        # Seeded determinism & evenness
        s1 = cct._choose_strided_shards(shards, 30, mode="seeded", seed=42)
        s2 = cct._choose_strided_shards(shards, 30, mode="seeded", seed=42)
        s3 = cct._choose_strided_shards(shards, 30, mode="seeded", seed=43)
        self.assertEqual(s1, s2)
        self.assertNotEqual(s1, s3)
        s_indices = [int(p.split("-")[1].split(".")[0]) for p in s1]
        for b in range(30):
            self.assertTrue(b * 10 <= s_indices[b] < (b + 1) * 10)

    def test_bucket_caps_backfill_per_domain_and_uniqueness(self):
        candidates = []
        # 50 domains each have 2 non_www_subdomain, plus first 10 domains also have 1 deep_path
        for i in range(50):
            dom = f"site{i:03d}.com"
            for j in range(2):
                candidates.append({
                    "url": f"https://sub{j}.{dom}/p",
                    "registrable_domain": dom,
                    "url_host_name": f"sub{j}.{dom}",
                    "has_www": 0,
                    "url_bucket": "non_www_subdomain",
                    "path_depth": 1,
                    "file_extension": "",
                    "canonical_key": f"sub{j}.{dom}/p",
                    "cc_fetch_time": "2026-12-01T00:00:00+00:00",
                    "fetch_status": 200,
                    "content_mime_type": "text/html",
                    "tranco_rank": i + 1,
                })
            # Duplicate canonical key should always be ignored
            candidates.append(dict(candidates[-1], url=f"http://sub1.{dom}/p/"))
            if i < 10:
                candidates.append({
                    "url": f"https://www.{dom}/news/item",
                    "registrable_domain": dom,
                    "url_host_name": f"www.{dom}",
                    "has_www": 1,
                    "url_bucket": "deep_path",
                    "path_depth": 2,
                    "file_extension": "",
                    "canonical_key": f"{dom}/news/item",
                    "cc_fetch_time": "2026-12-01T00:00:00+00:00",
                    "fetch_status": 200,
                    "content_mime_type": "text/html",
                    "tranco_rank": i + 1,
                })

        df, stats = cct._stratified_select(
            candidates=candidates,
            target_domains=40,
            target_max_urls=60,
            max_per_domain=2,
            seed=42,
            use_bucket_caps=True,
        )
        # Per-domain and uniqueness invariants
        self.assertLessEqual(len(df), 60)
        self.assertEqual(int(df["canonical_key"].duplicated().sum()), 0)
        self.assertLessEqual(int(df["registrable_domain"].value_counts().max()), 2)
        self.assertLessEqual(int(df["registrable_domain"].nunique()), 40)

        # Soft cap for non_www_subdomain = ceil(60 * 0.16) = 10; backfill must engage to fill remaining slots
        self.assertEqual(stats["bucket_caps"]["non_www_subdomain"], 10)
        self.assertEqual(stats["bucket_counts_pass1"]["non_www_subdomain"], 10)
        self.assertGreater(stats["backfilled_urls"], 0)
        self.assertGreater(stats["bucket_cap_overflow"]["non_www_subdomain"], 0)
        self.assertEqual(len(df), 60)

        # Validation report includes all new diversity fields
        rep = cct._build_validation_report(
            df,
            target_domains=40,
            target_min_urls=50,
            target_max_urls=60,
            max_per_domain=2,
            selection_stats=stats,
        )
        self.assertTrue(rep["ok"])
        self.assertIn("actual_bucket_shares", rep)
        self.assertIn("target_bucket_shares", rep)
        self.assertIn("bucket_by_has_www", rep)
        self.assertIn("bucket_cap_overflow", rep)
        self.assertAlmostEqual(sum(rep["actual_bucket_shares"].values()), 1.0, places=3)
        self.assertEqual(sum(rep["bucket_by_has_www"]["deep_path"].values()), rep["bucket_counts"].get("deep_path", 0))


if __name__ == "__main__":
    unittest.main()
