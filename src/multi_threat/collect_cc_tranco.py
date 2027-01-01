"""Standalone Common Crawl Parquet URL Index + Tranco legitimate URL collector.

Design goals:
  - Uses Common Crawl's columnar Parquet URL Index (`subset=warc`) via local DuckDB
    (`httpfs` column projection + row-group pruning). Never queries the rate-limited
    CDX API and never fetches or visits individual collected URLs.
  - Defaults to safe dry-run mode (zero network requests, zero writes) unless
    `--execute` is passed explicitly.
  - Approved target configuration:
      * 30,000 unique legitimate domains
      * 60,000-90,000 complete HTML URLs (PDFs & non-HTML assets excluded)
      * Random seed: 42
      * Original URLs preserved verbatim (scheme & www. untouched)
      * Domain-aware deduplication against PhiUSIIL and Kaggle datasets

Do NOT run with `--execute` until `duckdb` is installed in `.venv` and you are ready
to stream Common Crawl Parquet shards.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import zipfile

import numpy as np
import pandas as pd
import requests

try:
    from .url_features import (
        MULTIPART_SUFFIXES,
        SHORTENERS,
        _canonical_url_key,
        _is_valid_ipv4,
        _registrable_domain,
        _safe_parse_url,
    )
except ImportError:
    from url_features import (
        MULTIPART_SUFFIXES,
        SHORTENERS,
        _canonical_url_key,
        _is_valid_ipv4,
        _registrable_domain,
        _safe_parse_url,
    )

ROOT = Path(__file__).resolve().parents[2]
PHIUSIIL_CSV = ROOT / "data" / "phishing" / "PhiUSIIL_Phishing_URL_Dataset.csv"
KAGGLE_CSV = ROOT / "data" / "phishing" / "malicious_phish.csv"
DEFAULT_OUTPUT_CSV = ROOT / "data" / "phishing" / "cc_tranco_legit.csv"
DEFAULT_MANIFEST_JSON = ROOT / "data" / "phishing" / "cc_tranco_manifest.json"

COLLINFO_URL = "https://index.commoncrawl.org/collinfo.json"
CC_PATHS_TEMPLATE = "https://data.commoncrawl.org/crawl-data/{crawl_id}/cc-index-table.paths.gz"
CC_DATA_BASE = "https://data.commoncrawl.org/"
TRANCO_LIST_API_TEMPLATE = "https://tranco-list.eu/api/lists/id/{list_id}"
TRANCO_PERMANENT_URL_TEMPLATE = "https://tranco-list.eu/list/{list_id}"

# Approved configuration defaults
TARGET_UNIQUE_DOMAINS = 30_000
TARGET_MIN_URLS = 60_000
TARGET_MAX_URLS = 90_000
MAX_URLS_PER_DOMAIN = 3
TRANCO_POOL_SIZE = 100_000
RANDOM_SEED = 42
DEFAULT_NUM_SHARDS = 30
DEFAULT_SHARD_DELAY_SECONDS = 1.0
DEFAULT_PER_DOMAIN_OVERSAMPLE_MULTIPLIER = 4
DEFAULT_MAX_FAILED_SHARDS = 5
DEFAULT_USER_AGENT = "TrustFL-IDS-Research-Collector/1.0 (academic phishing dataset study)"

MIN_URL_LEN = 8
MAX_URL_LEN = 300
MAX_QUERY_PARAMS = 6

REQUIRED_PARQUET_COLUMNS = (
    "url",
    "url_host_registered_domain",
    "url_host_registry_suffix",
    "url_host_private_suffix",
    "url_path",
    "fetch_time",
    "fetch_status",
    "content_mime_type",
)

TRANCO_LIST_ID_RE = re.compile(r"^[A-Za-z0-9]{2,16}$")
CC_CRAWL_ID_RE = re.compile(r"^CC-MAIN-(\d{4})-(\d{2})$")
_BLOGSPOT_RE = re.compile(r"(?:^|\.)blogspot\.")

# Multi-tenant / user-generated hosting, shorteners, file-sharing, and dynamic-DNS blocklist.
# Intentionally avoids blocking generic CDNs (e.g., fastly.net, akamaized.net) or first-party
# website-builder domains (e.g., wix.com, shopify.com, webflow.com, notion.so).
BLOCKED_DOMAIN_SUFFIXES = tuple(sorted(set(SHORTENERS) | {
    # Blogging / customer-subdomain site builders / user-generated hosts
    "blogspot.com", "blogspot.co.uk", "blogspot.de", "blogspot.fr", "blogspot.es",
    "blogspot.it", "blogspot.in", "blogspot.jp", "blogspot.com.br", "blogspot.ro",
    "wordpress.com", "wixsite.com", "weebly.com", "sites.google.com", "tumblr.com",
    "squarespace.com", "notion.site", "webflow.io", "myshopify.com", "godaddysites.com",
    "canva.site", "framer.website", "framer.app", "carrd.co", "gitbook.io",
    "readthedocs.io", "medium.com", "substack.com", "patreon.com", "deviantart.com",
    "webs.com", "homestead.com", "tripod.com", "angelfire.com", "geocities.com",
    "geocities.jp", "free.fr",
    # Multi-tenant cloud / PaaS / serverless / object-storage hosting
    "amazonaws.com", "amazonaws.com.cn", "s3.amazonaws.com", "elasticbeanstalk.com",
    "awsapprunner.com", "awsglobalaccelerator.com", "cloudfront.net",
    "azurewebsites.net", "azureedge.net", "azurestaticapps.net", "azurecontainer.io",
    "cloudapp.azure.com", "core.windows.net", "trafficmanager.net", "powerappsportals.com",
    "appspot.com", "run.app", "cloudfunctions.net", "storage.googleapis.com",
    "googleusercontent.com", "firebaseapp.com", "web.app",
    "aliyuncs.com", "myqcloud.com", "dbankcloud.cn", "huaweicloud.com",
    "oraclecloud.com", "digitaloceanspaces.com", "ondigitalocean.app",
    "mybluemix.net", "workers.dev", "pages.dev", "r2.dev", "backblazeb2.com",
    "netlify.app", "vercel.app", "github.io", "gitlab.io", "bitbucket.io",
    "herokuapp.com", "herokudns.com", "surge.sh", "glitch.me", "repl.co",
    "replit.app", "render.com", "onrender.com", "railway.app", "fly.dev",
    "000webhostapp.com", "rf.gd", "infinityfreeapp.com", "epizy.com",
    # Extra shorteners / redirectors
    "t.me", "lnkd.in", "buff.ly", "rebrand.ly", "cutt.ly", "shorturl.at", "linktr.ee",
    "forms.gle",
    # File-sharing / open-redirect risks
    "drive.google.com", "docs.google.com", "dropbox.com", "onedrive.live.com",
    "sharepoint.com", "mediafire.com", "mega.nz", "wetransfer.com", "sendspace.com",
    "pastebin.com", "raw.githubusercontent.com", "ipfs.io",
    # Dynamic DNS / tunnels
    "duckdns.org", "no-ip.com", "no-ip.org", "ddns.net", "dyndns.org", "dyndns.com",
    "ngrok.io", "ngrok-free.app", "trycloudflare.com",
}))

# Strictly HTML-only: exclude PDFs and all non-HTML resource extensions
EXCLUDED_EXTENSIONS = frozenset({
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "rtf", "csv", "txt",
    "jpg", "jpeg", "png", "gif", "svg", "webp", "bmp", "tiff", "ico", "avif",
    "css", "js", "mjs", "map", "json", "xml", "rss", "atom", "yaml", "yml", "toml",
    "woff", "woff2", "ttf", "otf", "eot",
    "mp4", "webm", "avi", "mov", "mkv", "flv", "wmv", "mp3", "wav", "ogg", "m4a", "flac",
    "zip", "rar", "7z", "tar", "gz", "bz2", "xz", "tgz",
    "exe", "msi", "dmg", "pkg", "deb", "rpm", "apk", "iso", "bin", "wasm",
})

ALLOWED_HTML_EXTENSIONS = frozenset({
    "", "html", "htm", "shtml", "xhtml", "php", "php3", "php4", "php5", "phtml",
    "asp", "aspx", "jsp", "jspx", "cfm", "cgi", "pl", "do", "action",
})

EXCLUDED_PATH_PREFIXES = (
    "/robots.txt", "/sitemap", "/wp-admin", "/wp-json", "/wp-login.php",
    "/cdn-cgi/", "/.well-known/", "/feed/", "/api/", "/graphql",
)

SENSITIVE_QUERY_RE = re.compile(
    r"(?:^|[?&])(sessionid|phpsessid|jsessionid|sid|token|access_token|id_token|"
    r"refresh_token|password|passwd|pwd|apikey|api_key|secret|oauth|code|auth|email)=",
    re.IGNORECASE,
)

BUCKET_ORDER = (
    "homepage",
    "deep_path",
    "shallow_path",
    "query_param",
    "non_www_subdomain",
)

# Relative target shares across the corpus (guides bucket diversity)
TARGET_BUCKET_SHARES = {
    "homepage": 0.18,
    "deep_path": 0.32,
    "shallow_path": 0.18,
    "query_param": 0.16,
    "non_www_subdomain": 0.16,
}

OUTPUT_COLUMNS = [
    "url",
    "label",
    "source_dataset",
    "cc_crawl_id",
    "cc_fetch_time",
    "tranco_list_id",
    "tranco_rank",
    "registrable_domain",
    "url_host_name",
    "has_www",
    "url_bucket",
    "path_depth",
    "file_extension",
    "content_mime_type",
    "fetch_status",
    "canonical_key",
    "collected_at",
]


def _matches_blocked_suffix(name: str) -> bool:
    clean = (name or "").lower().rstrip(".")
    if clean.startswith("www."):
        clean = clean[4:]
    if not clean or _is_valid_ipv4(clean):
        return True
    if _BLOGSPOT_RE.search(clean):
        return True
    return any(clean == b or clean.endswith(f".{b}") for b in BLOCKED_DOMAIN_SUFFIXES)


def _is_blocked_domain(domain: str, hostname: str | None = None) -> bool:
    """Check both registrable domain and (when provided) full hostname against blocklist."""
    if _matches_blocked_suffix(domain):
        return True
    if hostname is not None and _matches_blocked_suffix(hostname):
        return True
    return False


def _extract_extension(path: str) -> str:
    last_seg = (path or "").rstrip("/").rsplit("/", 1)[-1]
    if "." not in last_seg or last_seg.startswith("."):
        return ""
    ext = last_seg.rsplit(".", 1)[-1].lower()
    if len(ext) > 8 or not ext.isalnum():
        return ""
    return ext


def _classify_url_bucket(host: str, path: str, query: str, reg_domain: str) -> tuple[str, int, int]:
    """Return (bucket_name, path_depth, has_www)."""
    host_l = (host or "").lower().rstrip(".")
    has_www = 1 if host_l.startswith("www.") else 0
    host_no_www = host_l[4:] if has_www else host_l
    is_non_www_sub = host_no_www != reg_domain and host_no_www.endswith(f".{reg_domain}")

    segments = [s for s in (path or "").split("/") if s]
    path_depth = len(segments)
    has_query = bool((query or "").strip())

    if is_non_www_sub:
        return "non_www_subdomain", path_depth, has_www
    if has_query:
        return "query_param", path_depth, has_www
    if path_depth == 0:
        return "homepage", 0, has_www
    if path_depth == 1:
        return "shallow_path", 1, has_www
    return "deep_path", path_depth, has_www


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_existing_dedup_sets() -> tuple[set[str], set[str], dict]:
    """Build canonical-URL and malicious-domain sets from PhiUSIIL and Kaggle."""
    existing_canonical_urls: set[str] = set()
    malicious_domains: set[str] = set()
    stats = {"phiusiil_rows_scanned": 0, "kaggle_rows_scanned": 0}

    if PHIUSIIL_CSV.exists():
        phi = pd.read_csv(PHIUSIIL_CSV, usecols=["URL", "label"])
        stats["phiusiil_rows_scanned"] = int(len(phi))
        for raw_url, lbl in zip(phi["URL"].dropna().astype(str), phi["label"].dropna().astype(int)):
            ckey, dom = _canonical_url_key(raw_url)
            existing_canonical_urls.add(ckey)
            if lbl == 0:  # PhiUSIIL inverted: 0 = phishing
                malicious_domains.add(dom)

    if KAGGLE_CSV.exists():
        kag = pd.read_csv(KAGGLE_CSV, usecols=["url", "type"])
        stats["kaggle_rows_scanned"] = int(len(kag))
        for raw_url, typ in zip(kag["url"].dropna().astype(str), kag["type"].dropna().astype(str)):
            ckey, dom = _canonical_url_key(raw_url)
            existing_canonical_urls.add(ckey)
            if typ != "benign":  # Exclude domains seen in phishing, defacement, OR malware
                malicious_domains.add(dom)

    stats["existing_canonical_urls_count"] = len(existing_canonical_urls)
    stats["existing_malicious_domains_count"] = len(malicious_domains)
    return existing_canonical_urls, malicious_domains, stats


def _validate_runtime_args(args: argparse.Namespace) -> None:
    """Validate CLI arguments and protect existing datasets/artifacts before any I/O."""
    if args.target_domains < 1:
        raise ValueError("--target-domains must be >= 1")
    if args.target_min_urls < 1:
        raise ValueError("--target-min-urls must be >= 1")
    if args.target_max_urls < args.target_min_urls:
        raise ValueError("--target-max-urls must be >= --target-min-urls")
    if args.max_per_domain < 1:
        raise ValueError("--max-per-domain must be >= 1")
    if args.tranco_pool_size < args.target_domains:
        raise ValueError("--tranco-pool-size must be >= --target-domains")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if args.max_rows_per_shard < 1:
        raise ValueError("--max-rows-per-shard must be >= 1")
    if args.per_domain_oversample < args.max_per_domain:
        raise ValueError("--per-domain-oversample must be >= --max-per-domain")
    if args.shard_delay_seconds < 0:
        raise ValueError("--shard-delay-seconds must be >= 0")
    if args.max_failed_shards < 0:
        raise ValueError("--max-failed-shards must be >= 0")

    out_csv = Path(args.output_csv).resolve()
    out_manifest = Path(args.manifest_json).resolve()
    if out_csv == out_manifest:
        raise ValueError("--output-csv and --manifest-json must be different files")

    protected_exact = {PHIUSIIL_CSV.resolve(), KAGGLE_CSV.resolve()}
    protected_dirs = {(ROOT / "models").resolve(), (ROOT / "results").resolve()}
    for target in (out_csv, out_manifest):
        if target in protected_exact:
            raise ValueError(f"Refusing to overwrite protected dataset file: {target}")
        if any(parent == pdir or pdir in target.parents for pdir in protected_dirs for parent in (target.parent,)):
            raise ValueError(f"Refusing to write collector output into protected directory: {target}")


def _validate_crawl_id(crawl_id: str | None) -> str:
    """Require an explicitly pinned, well-formed Common Crawl ID for execution."""
    cleaned = (crawl_id or "").strip()
    if not cleaned:
        raise ValueError(
            "An explicit pinned Common Crawl ID is required for --execute. "
            "Pass --crawl-id <CC-MAIN-YYYY-WW> (lookup IDs via https://index.commoncrawl.org/collinfo.json)."
        )
    if any(tok in cleaned.upper() for tok in ("XX", "YY", "<", ">", "PLACEHOLDER", "LATEST")):
        raise ValueError(
            f"Placeholder --crawl-id '{cleaned}' is not allowed for --execute. "
            "Pass a real completed crawl ID such as CC-MAIN-2026-17."
        )
    match = CC_CRAWL_ID_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"Invalid --crawl-id '{cleaned}'. Expected format CC-MAIN-YYYY-WW "
            "(for example, CC-MAIN-2026-17)."
        )
    week = int(match.group(2))
    if not (1 <= week <= 53):
        raise ValueError(
            f"Invalid week number in --crawl-id '{cleaned}'. Expected 01-53."
        )
    return cleaned


def _validate_tranco_list_id(list_id: str | None) -> str:
    """Require an explicitly pinned, well-formed Tranco List ID for execution."""
    cleaned = (list_id or "").strip()
    if not cleaned or cleaned.upper() == "UNPINNED_LATEST":
        raise ValueError(
            "An explicit pinned Tranco List ID is required for --execute. "
            "Pass --tranco-list-id <ID> (lookup IDs via https://tranco-list.eu/api "
            "or https://tranco-list.eu/lists)."
        )
    if any(tok in cleaned.upper() for tok in ("<", ">", "PLACEHOLDER", "EXAMPLE")):
        raise ValueError(
            f"Placeholder --tranco-list-id '{cleaned}' is not allowed for --execute."
        )
    if not TRANCO_LIST_ID_RE.fullmatch(cleaned):
        raise ValueError(
            f"Invalid --tranco-list-id '{cleaned}'. Expected 2-16 alphanumeric characters."
        )
    return cleaned


def _validate_tranco_download_url(download_url: str | None, expected_list_id: str) -> str:
    """Verify Tranco download URL uses HTTPS, tranco-list.eu, and exact list ID path segment."""
    cleaned = (download_url or "").strip()
    if not cleaned:
        raise RuntimeError(
            f"Tranco metadata for '{expected_list_id}' did not include a 'download' URL; "
            "refusing to fall back to unpinned latest list."
        )
    _, has_scheme, parsed, host, path, _, _ = _safe_parse_url(cleaned)
    if not has_scheme or parsed is None or parsed.scheme.lower() != "https":
        raise RuntimeError(
            f"Tranco download URL must use HTTPS (got '{cleaned}')."
        )
    if host != "tranco-list.eu":
        raise RuntimeError(
            f"Tranco download URL must belong to 'tranco-list.eu' (got host '{host}' in '{cleaned}')."
        )
    path_segments = [seg for seg in (path or "").split("/") if seg]
    if expected_list_id not in path_segments:
        raise RuntimeError(
            f"Tranco download URL '{cleaned}' does not contain exact list ID segment '{expected_list_id}'."
        )
    return cleaned


def _choose_strided_shards(
    warc_paths: list[str],
    num_shards: int,
    mode: str = "midpoint",
    seed: int = RANDOM_SEED,
) -> list[str]:
    """Select `num_shards` evenly distributed shards across equal-width bins.

    - mode='midpoint': deterministic bin center (avoids extreme 0 / N-1 shards).
    - mode='seeded':   deterministic seeded random choice inside each bin.
    """
    if not warc_paths:
        raise ValueError("Cannot select shards: filtered subset=warc manifest list is empty.")
    if num_shards <= 0:
        raise ValueError("--num-shards must be >= 1")
    if mode not in ("midpoint", "seeded"):
        raise ValueError(f"Unsupported shard sampling mode '{mode}'. Use 'midpoint' or 'seeded'.")
    if num_shards >= len(warc_paths):
        return list(warc_paths)

    bins = np.array_split(np.arange(len(warc_paths), dtype=int), num_shards)
    rng = np.random.default_rng(seed) if mode == "seeded" else None
    chosen: list[str] = []
    for b in bins:
        if len(b) == 0:
            continue
        if mode == "midpoint":
            idx = int(b[len(b) // 2])
        else:
            idx = int(b[int(rng.integers(0, len(b)))])
        chosen.append(warc_paths[idx])
    return chosen


def _resolve_cc_crawl(session: requests.Session, pinned_crawl_id: str | None) -> tuple[str, dict]:
    resp = session.get(COLLINFO_URL, timeout=30)
    resp.raise_for_status()
    crawls = resp.json()
    if not crawls:
        raise RuntimeError("Empty collinfo.json returned by Common Crawl")

    if pinned_crawl_id is not None:
        validated_id = _validate_crawl_id(pinned_crawl_id)
        for entry in crawls:
            if entry.get("id") == validated_id:
                return validated_id, entry
        raise ValueError(f"Requested crawl ID '{validated_id}' not found in collinfo.json")

    # Helper fallback (NOT used during --execute): sort explicitly by completion date & ID
    ordered = sorted(
        (c for c in crawls if isinstance(c, dict) and c.get("id")),
        key=lambda c: (str(c.get("to") or ""), str(c.get("id") or "")),
        reverse=True,
    )
    if not ordered:
        raise RuntimeError("No valid crawl entries found in collinfo.json")
    chosen = ordered[0]
    return str(chosen["id"]), chosen


def _build_warc_parquet_regex(crawl_id: str) -> re.Pattern[str]:
    """Match strict Common Crawl subset=warc Spark Parquet filenames for one pinned crawl ID."""
    return re.compile(
        rf"^cc-index/table/cc-main/warc/crawl={re.escape(crawl_id)}/subset=warc/"
        r"part-\d{5}-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
        r"\.c\d{3}\.(?:zstd|gz)\.parquet$"
    )


def _filter_warc_parquet_paths(all_paths: list[str], crawl_id: str) -> list[str]:
    """Filter manifest lines strictly to subset=warc Parquet files for `crawl_id`."""
    expected_re = _build_warc_parquet_regex(crawl_id)
    cleaned = [line.strip() for line in all_paths if line and line.strip()]
    warc_paths = sorted(p for p in cleaned if expected_re.fullmatch(p))

    if not warc_paths:
        raise RuntimeError(
            f"No subset=warc Parquet files matched crawl '{crawl_id}' "
            f"(total manifest lines: {len(cleaned)})."
        )
    # Defense-in-depth: ensure no unintended subsets or other crawls leaked through
    bad = [
        p for p in warc_paths
        if f"crawl={crawl_id}/subset=warc/" not in p
        or "subset=crawldiagnostics" in p
        or "subset=robotstxt" in p
        or ".." in p
    ]
    if bad:
        raise RuntimeError(f"Unexpected non-warc or wrong-crawl paths in filtered manifest: {bad[:3]}")
    return warc_paths


def _fetch_warc_parquet_paths(session: requests.Session, crawl_id: str) -> tuple[list[str], str, str]:
    manifest_url = CC_PATHS_TEMPLATE.format(crawl_id=crawl_id)
    try:
        resp = session.get(manifest_url, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to download Common Crawl Parquet manifest for {crawl_id} from {manifest_url}: {exc}"
        ) from exc

    manifest_sha256 = hashlib.sha256(resp.content).hexdigest()
    text = gzip.decompress(resp.content).decode("utf-8")
    all_paths = text.splitlines()
    warc_paths = _filter_warc_parquet_paths(all_paths, crawl_id)
    return warc_paths, manifest_url, manifest_sha256


def _fetch_tranco_pool(
    session: requests.Session,
    pool_size: int,
    pinned_list_id: str,
) -> tuple[pd.DataFrame, str, str, dict]:
    """Download a pinned, verified Tranco domain list and confirm snapshot identity."""
    list_id = _validate_tranco_list_id(pinned_list_id)
    meta_url = TRANCO_LIST_API_TEMPLATE.format(list_id=list_id)
    try:
        meta_resp = session.get(meta_url, timeout=30)
        meta_resp.raise_for_status()
        meta = meta_resp.json()
    except (requests.RequestException, ValueError) as exc:
        raise RuntimeError(
            f"Failed to fetch/parse Tranco metadata for pinned list ID '{list_id}' "
            f"from {meta_url}: {exc}"
        ) from exc

    if not isinstance(meta, dict):
        raise RuntimeError(f"Tranco metadata response for '{list_id}' is not a JSON object.")

    raw_meta_list_id = meta.get("list_id")
    if raw_meta_list_id is None or not str(raw_meta_list_id).strip():
        raise RuntimeError(
            f"Tranco metadata for '{list_id}' is missing required 'list_id' field."
        )
    api_returned_list_id = str(raw_meta_list_id).strip()
    if api_returned_list_id != list_id:
        raise RuntimeError(
            f"Tranco metadata list_id mismatch: requested '{list_id}', got '{api_returned_list_id}'."
        )
    if meta.get("failed") is True:
        raise RuntimeError(f"Tranco list ID '{list_id}' is marked failed by the Tranco API.")
    if meta.get("available") is not True:
        raise RuntimeError(
            f"Tranco list ID '{list_id}' is not confirmed available "
            f"(available={meta.get('available')!r})."
        )

    download_url = _validate_tranco_download_url(meta.get("download"), list_id)

    try:
        resp = session.get(download_url, timeout=60)
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Failed to download Tranco list '{list_id}' from {download_url}: {exc}"
        ) from exc

    raw_header_list_id = resp.headers.get("X-Tranco-List-Id")
    header_list_id = raw_header_list_id.strip() if raw_header_list_id is not None and raw_header_list_id.strip() else None
    if header_list_id is not None:
        header_id_matched: bool | None = header_list_id == list_id
        if not header_id_matched:
            raise RuntimeError(
                f"Downloaded Tranco response header X-Tranco-List-Id mismatch: "
                f"requested '{list_id}', got '{header_list_id}'."
            )
    else:
        header_id_matched = None

    content = resp.content
    download_sha256 = hashlib.sha256(content).hexdigest()
    if download_url.lower().endswith(".zip") or zipfile.is_zipfile(io.BytesIO(content)):
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = zf.namelist()
            if not names:
                raise RuntimeError(f"Downloaded Tranco ZIP for '{list_id}' is empty.")
            df = pd.read_csv(zf.open(names[0]), header=None, names=["rank", "domain"])
    else:
        df = pd.read_csv(io.BytesIO(content), header=None, names=["rank", "domain"])

    if df.empty or len(df.columns) != 2:
        raise RuntimeError(f"Downloaded Tranco list '{list_id}' has unexpected empty/invalid CSV structure.")

    df = df.sort_values("rank", ascending=True).head(pool_size).copy()
    df["domain"] = df["domain"].astype(str).str.strip().str.lower().str.rstrip(".")
    df["rank"] = df["rank"].astype(int)
    permanent_url = TRANCO_PERMANENT_URL_TEMPLATE.format(list_id=list_id)
    verification = {
        "api_metadata_url": meta_url,
        "download_url": download_url,
        "api_returned_list_id": api_returned_list_id,
        "header_list_id": header_list_id,
        "api_id_matched": True,
        "download_url_matched_id": True,
        "header_id_matched": header_id_matched,
        "download_sha256": download_sha256,
        "created_on": meta.get("created_on"),
        "configuration": meta.get("configuration"),
    }
    return df, list_id, permanent_url, verification


def _load_httpfs(con) -> None:
    """Load cached DuckDB httpfs extension first; install only if unavailable."""
    try:
        con.execute("LOAD httpfs;")
    except Exception:
        con.execute("INSTALL httpfs; LOAD httpfs;")


def _verify_parquet_schema(con, shard_url: str) -> list[str]:
    """Verify required Parquet columns exist in actual Common Crawl shard schema."""
    try:
        schema_rows = con.execute("DESCRIBE SELECT * FROM read_parquet(?)", [shard_url]).fetchall()
    except Exception as exc:
        raise RuntimeError(
            f"Unable to inspect Parquet schema from shard {shard_url}. "
            f"Verify network connectivity, crawl ID, and shard availability. Error: {exc}"
        ) from exc

    actual_cols = [str(r[0]) for r in schema_rows]
    actual_lower = {c.lower() for c in actual_cols}
    missing = [c for c in REQUIRED_PARQUET_COLUMNS if c.lower() not in actual_lower]
    if missing:
        raise RuntimeError(
            f"Common Crawl Parquet schema mismatch in {shard_url}. "
            f"Missing required columns: {missing}. Available columns: {actual_cols}"
        )
    return actual_cols


def _is_private_multi_tenant_suffix(
    private_suffix: str | None,
    registry_suffix: str | None,
) -> bool:
    """Return True when Common Crawl flags a PSL private suffix (private != registry).

    In Common Crawl Parquet shards, `url_host_private_suffix` is populated for normal
    public domains too (e.g., 'com', 'ro', 'co.uk'), matching `url_host_registry_suffix`.
    A private multi-tenant suffix (e.g., 'blogspot.com', 'github.io', 'amazonaws.com')
    occurs strictly when `url_host_private_suffix` is non-empty and differs from
    `url_host_registry_suffix`.
    """
    priv = (str(private_suffix).strip().lower().rstrip(".")) if private_suffix is not None else ""
    reg = (str(registry_suffix).strip().lower().rstrip(".")) if registry_suffix is not None else ""
    if not priv or not reg:
        return False
    return priv != reg


def _validate_candidate_row(
    raw_url: str,
    reg_domain: str,
    allowed_domains: set[str],
    existing_canonical_urls: set[str],
    malicious_domains: set[str],
    counters: dict[str, int],
    private_suffix: str | None = None,
    registry_suffix: str | None = None,
    exclude_private_suffix: bool = True,
) -> dict | None:
    if not raw_url or len(raw_url) < MIN_URL_LEN or len(raw_url) > MAX_URL_LEN:
        counters["drop_length"] += 1
        return None
    if any(ch.isspace() or ord(ch) < 32 for ch in raw_url):
        counters["drop_whitespace_or_control"] += 1
        return None

    _, has_scheme, parsed, host, path, query, _ = _safe_parse_url(raw_url)
    if not has_scheme or parsed is None or parsed.scheme.lower() not in ("http", "https"):
        counters["drop_bad_scheme"] += 1
        return None
    if not host or _is_valid_ipv4(host):
        counters["drop_invalid_or_ip_host"] += 1
        return None

    if exclude_private_suffix and _is_private_multi_tenant_suffix(private_suffix, registry_suffix):
        counters.setdefault("drop_private_suffix", 0)
        counters["drop_private_suffix"] += 1
        return None

    computed_dom = _registrable_domain(host)
    if computed_dom != reg_domain or computed_dom not in allowed_domains:
        counters["drop_domain_mismatch_or_unranked"] += 1
        return None
    if _is_blocked_domain(computed_dom, host):
        counters["drop_blocked_domain"] += 1
        return None
    if computed_dom in malicious_domains:
        counters["drop_existing_malicious_domain"] += 1
        return None

    ext = _extract_extension(path)
    if ext in EXCLUDED_EXTENSIONS or ext not in ALLOWED_HTML_EXTENSIONS:
        counters["drop_non_html_extension"] += 1
        return None

    path_low = path.lower()
    if any(path_low.startswith(prefix) for prefix in EXCLUDED_PATH_PREFIXES):
        counters["drop_excluded_path_prefix"] += 1
        return None

    q_params = [p for p in query.split("&") if p]
    if len(q_params) > MAX_QUERY_PARAMS:
        counters["drop_too_many_query_params"] += 1
        return None
    if "@" in query or SENSITIVE_QUERY_RE.search(raw_url):
        counters["drop_sensitive_query"] += 1
        return None

    canonical_key, _ = _canonical_url_key(raw_url)
    if canonical_key in existing_canonical_urls:
        counters["drop_duplicate_existing_dataset"] += 1
        return None

    bucket, path_depth, has_www = _classify_url_bucket(host, path, query, computed_dom)
    return {
        "url": raw_url,
        "registrable_domain": computed_dom,
        "url_host_name": host,
        "has_www": has_www,
        "url_bucket": bucket,
        "path_depth": path_depth,
        "file_extension": ext,
        "canonical_key": canonical_key,
    }


def _stratified_select(
    candidates: list[dict],
    target_domains: int,
    target_max_urls: int,
    max_per_domain: int,
    seed: int,
    use_bucket_caps: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Two-pass domain-stratified selection with soft global URL bucket caps.

    Pass 1: Favor distinct buckets per domain that remain under their global soft cap
            derived from TARGET_BUCKET_SHARES.
    Pass 2: Backfill remaining unused domain slots up to `max_per_domain` and
            `target_max_urls` (distinct buckets first, then remaining URLs),
            recording any overflow above soft caps.
    """
    rng = np.random.default_rng(seed)
    by_domain: dict[str, list[dict]] = {}
    seen_canonical: set[str] = set()

    for row in candidates:
        ck = row["canonical_key"]
        if ck in seen_canonical:
            continue
        seen_canonical.add(ck)
        by_domain.setdefault(row["registrable_domain"], []).append(row)

    domains = sorted(by_domain.keys())
    rng.shuffle(domains)
    domains = domains[:target_domains]

    bucket_caps = (
        {b: int(math.ceil(target_max_urls * share)) for b, share in TARGET_BUCKET_SHARES.items()}
        if use_bucket_caps
        else {b: int(target_max_urls) for b in BUCKET_ORDER}
    )
    global_bucket_counts = {b: 0 for b in BUCKET_ORDER}

    dom_buckets: dict[str, dict[str, list[dict]]] = {}
    dom_rows_shuffled: dict[str, list[dict]] = {}
    dom_picked: dict[str, list[dict]] = {}
    used_keys: set[str] = set()
    used_buckets_per_dom: dict[str, set[str]] = {}
    total_selected = 0

    # Pre-shuffle candidates inside each domain & bucket
    for dom in domains:
        rows = list(by_domain[dom])
        rng.shuffle(rows)
        dom_rows_shuffled[dom] = rows
        bmap: dict[str, list[dict]] = {}
        for r in rows:
            bmap.setdefault(r["url_bucket"], []).append(r)
        dom_buckets[dom] = bmap
        dom_picked[dom] = []
        used_buckets_per_dom[dom] = set()

    # Pass 1: Respect soft global bucket caps while favoring distinct buckets per domain
    for dom in domains:
        if total_selected >= target_max_urls:
            break
        bkeys = list(dom_buckets[dom].keys())
        rng.shuffle(bkeys)
        # First take distinct under-cap buckets
        for b in bkeys:
            if len(dom_picked[dom]) >= max_per_domain or total_selected >= target_max_urls:
                break
            if global_bucket_counts.get(b, 0) >= bucket_caps.get(b, target_max_urls):
                continue
            r = dom_buckets[dom][b][0]
            if r["canonical_key"] in used_keys:
                continue
            dom_picked[dom].append(r)
            used_keys.add(r["canonical_key"])
            used_buckets_per_dom[dom].add(b)
            global_bucket_counts[b] = global_bucket_counts.get(b, 0) + 1
            total_selected += 1

        # Then fill remaining per-domain slots from any under-cap candidates
        if len(dom_picked[dom]) < max_per_domain and total_selected < target_max_urls:
            for r in dom_rows_shuffled[dom]:
                if len(dom_picked[dom]) >= max_per_domain or total_selected >= target_max_urls:
                    break
                b = r["url_bucket"]
                if r["canonical_key"] in used_keys:
                    continue
                if global_bucket_counts.get(b, 0) >= bucket_caps.get(b, target_max_urls):
                    continue
                dom_picked[dom].append(r)
                used_keys.add(r["canonical_key"])
                used_buckets_per_dom[dom].add(b)
                global_bucket_counts[b] = global_bucket_counts.get(b, 0) + 1
                total_selected += 1

    pass1_counts = dict(global_bucket_counts)
    backfilled_urls = 0

    # Pass 2: Backfill unused slots if total_selected < target_max_urls
    if total_selected < target_max_urls:
        # Prefer distinct unused buckets per domain first
        for dom in domains:
            if total_selected >= target_max_urls:
                break
            if len(dom_picked[dom]) >= max_per_domain:
                continue
            bkeys = list(dom_buckets[dom].keys())
            rng.shuffle(bkeys)
            for b in bkeys:
                if len(dom_picked[dom]) >= max_per_domain or total_selected >= target_max_urls:
                    break
                if b in used_buckets_per_dom[dom]:
                    continue
                r = dom_buckets[dom][b][0]
                if r["canonical_key"] in used_keys:
                    continue
                dom_picked[dom].append(r)
                used_keys.add(r["canonical_key"])
                used_buckets_per_dom[dom].add(b)
                global_bucket_counts[b] = global_bucket_counts.get(b, 0) + 1
                total_selected += 1
                backfilled_urls += 1

        # Then any remaining unused candidate up to max_per_domain
        for dom in domains:
            if total_selected >= target_max_urls:
                break
            if len(dom_picked[dom]) >= max_per_domain:
                continue
            for r in dom_rows_shuffled[dom]:
                if len(dom_picked[dom]) >= max_per_domain or total_selected >= target_max_urls:
                    break
                if r["canonical_key"] in used_keys:
                    continue
                b = r["url_bucket"]
                dom_picked[dom].append(r)
                used_keys.add(r["canonical_key"])
                used_buckets_per_dom[dom].add(b)
                global_bucket_counts[b] = global_bucket_counts.get(b, 0) + 1
                total_selected += 1
                backfilled_urls += 1

    selected_rows: list[dict] = []
    for dom in domains:
        selected_rows.extend(dom_picked[dom])

    bucket_cap_overflow = {
        b: int(max(0, global_bucket_counts.get(b, 0) - bucket_caps.get(b, target_max_urls)))
        for b in BUCKET_ORDER
    }
    selection_stats = {
        "use_bucket_caps": bool(use_bucket_caps),
        "target_bucket_shares": dict(TARGET_BUCKET_SHARES),
        "bucket_caps": bucket_caps,
        "bucket_counts_pass1": pass1_counts,
        "bucket_counts_final": dict(global_bucket_counts),
        "backfilled_urls": int(backfilled_urls),
        "bucket_cap_overflow": bucket_cap_overflow,
    }
    return pd.DataFrame(selected_rows), selection_stats


def _build_validation_report(
    df: pd.DataFrame,
    target_domains: int,
    target_min_urls: int,
    target_max_urls: int,
    max_per_domain: int,
    selection_stats: dict | None = None,
) -> dict:
    if df.empty:
        return {"ok": False, "reason": "empty_dataframe"}
    dup_canonical = int(df["canonical_key"].duplicated().sum())
    pdf_count = int((df["file_extension"].str.lower() == "pdf").sum())
    non_200 = int((df["fetch_status"] != 200).sum())
    non_html = int((df["content_mime_type"] != "text/html").sum())
    unique_domains = int(df["registrable_domain"].nunique())
    max_urls_seen_for_domain = int(df["registrable_domain"].value_counts().max())
    total_urls = int(len(df))
    tld_counts = (
        df["registrable_domain"]
        .map(lambda d: ".".join(d.split(".")[-2:]) if len(d.split(".")) >= 3 and ".".join(d.split(".")[-2:]) in MULTIPART_SUFFIXES else d.split(".")[-1])
        .value_counts()
        .head(20)
        .to_dict()
    )
    bucket_counts = {k: int(v) for k, v in df["url_bucket"].value_counts().items()}
    actual_bucket_shares = {
        b: round(float(bucket_counts.get(b, 0) / total_urls), 4)
        for b in BUCKET_ORDER
    }
    bucket_by_has_www: dict[str, dict[str, int]] = {}
    for b in BUCKET_ORDER:
        sub = df[df["url_bucket"] == b]
        bucket_by_has_www[b] = {
            "0": int((sub["has_www"] == 0).sum()),
            "1": int((sub["has_www"] == 1).sum()),
        }
    ok = (
        dup_canonical == 0
        and pdf_count == 0
        and non_200 == 0
        and non_html == 0
        and max_urls_seen_for_domain <= max_per_domain
        and unique_domains <= target_domains
        and total_urls <= target_max_urls
        and total_urls >= target_min_urls
    )
    report = {
        "ok": ok,
        "total_urls": total_urls,
        "unique_domains": unique_domains,
        "max_urls_per_domain_observed": max_urls_seen_for_domain,
        "max_urls_per_domain_limit": max_per_domain,
        "within_url_target_range": target_min_urls <= total_urls <= target_max_urls,
        "duplicate_canonical_keys": dup_canonical,
        "pdf_urls_found": pdf_count,
        "non_200_count": non_200,
        "non_html_mime_count": non_html,
        "bucket_counts": bucket_counts,
        "actual_bucket_shares": actual_bucket_shares,
        "target_bucket_shares": dict(TARGET_BUCKET_SHARES),
        "bucket_by_has_www": bucket_by_has_www,
        "has_www_share": round(float(df["has_www"].mean()), 4),
        "https_share": round(float(df["url"].str.lower().str.startswith("https://").mean()), 4),
        "top_tlds_and_multipart_suffixes": {str(k): int(v) for k, v in tld_counts.items()},
    }
    if selection_stats is not None:
        report["bucket_caps"] = selection_stats["bucket_caps"]
        report["bucket_cap_overflow"] = selection_stats["bucket_cap_overflow"]
        report["backfilled_urls"] = selection_stats["backfilled_urls"]
        report["use_bucket_caps"] = selection_stats["use_bucket_caps"]
    return report


def _print_dry_run_plan(args: argparse.Namespace) -> None:
    _validate_runtime_args(args)
    plan = {
        "mode": "DRY_RUN (no network calls, no downloads, no files written)",
        "approved_configuration": {
            "target_unique_domains": args.target_domains,
            "target_min_urls": args.target_min_urls,
            "target_max_urls": args.target_max_urls,
            "max_urls_per_domain": args.max_per_domain,
            "per_domain_oversample_per_shard": args.per_domain_oversample,
            "tranco_pool_size": args.tranco_pool_size,
            "html_only_exclude_pdfs": True,
            "preserve_original_urls": True,
            "random_seed": args.seed,
            "allow_partial": bool(args.allow_partial),
        },
        "source_pinning": {
            "common_crawl_collinfo": COLLINFO_URL,
            "pinned_crawl_id": args.crawl_id or "REQUIRED_FOR_EXECUTE",
            "cc_parquet_manifest_template": CC_PATHS_TEMPLATE,
            "cc_subset": "strict regex: ^cc-index/table/cc-main/warc/crawl=<ID>/subset=warc/part-\\d{5}-<uuid>\\.c\\d{3}\\.(?:zstd|gz)\\.parquet$",
            "required_parquet_columns": list(REQUIRED_PARQUET_COLUMNS),
            "exclude_private_suffix": not args.include_private_suffix,
            "shard_sampling_mode": args.shard_sampling,
            "intra_shard_sampling": "deterministic hash(url || seed) + per-domain ROW_NUMBER() (no alphabetical LIMIT bias)",
            "use_bucket_caps": not args.disable_bucket_caps,
            "target_bucket_shares": dict(TARGET_BUCKET_SHARES),
            "strided_shards_planned": args.num_shards,
            "max_rows_per_shard": args.max_rows_per_shard,
            "max_failed_shards": args.max_failed_shards,
            "shard_delay_seconds": args.shard_delay_seconds,
            "tranco_api_template": TRANCO_LIST_API_TEMPLATE,
            "pinned_tranco_list_id": args.tranco_list_id or "REQUIRED_FOR_EXECUTE",
            "tranco_unpinned_fallback_disabled": True,
        },
        "filtering_and_dedup": {
            "blocked_domain_suffixes_count": len(BLOCKED_DOMAIN_SUFFIXES),
            "excluded_extensions_count": len(EXCLUDED_EXTENSIONS),
            "pdf_excluded": True,
            "allowed_html_extensions": sorted(ALLOWED_HTML_EXTENSIONS),
            "excluded_path_prefixes": list(EXCLUDED_PATH_PREFIXES),
            "url_length_bounds": [MIN_URL_LEN, MAX_URL_LEN],
            "max_query_params": MAX_QUERY_PARAMS,
            "dedup_read_only_sources": [
                str(PHIUSIIL_CSV.relative_to(ROOT).as_posix()),
                str(KAGGLE_CSV.relative_to(ROOT).as_posix()),
            ],
            "drop_domains_seen_in_malicious_classes": True,
        },
        "planned_outputs": {
            "csv": str(Path(args.output_csv).as_posix()),
            "manifest": str(Path(args.manifest_json).as_posix()),
            "columns": OUTPUT_COLUMNS,
        },
    }
    print(json.dumps(plan, indent=2))


def run_collection(args: argparse.Namespace) -> None:
    _validate_runtime_args(args)
    pinned_crawl_id = _validate_crawl_id(args.crawl_id)
    pinned_tranco_id = _validate_tranco_list_id(args.tranco_list_id)

    try:
        import duckdb  # noqa: PLC0415
    except ImportError as exc:
        raise RuntimeError(
            "duckdb is not installed in this Python environment. "
            "Install it first with: .venv\\Scripts\\python.exe -m pip install duckdb"
        ) from exc

    duckdb_version = getattr(duckdb, "__version__", None)
    started_at = datetime.now(timezone.utc).isoformat()
    session = requests.Session()
    session.headers.update({"User-Agent": DEFAULT_USER_AGENT})

    # 1. Verify pinned Common Crawl crawl ID and select evenly distributed subset=warc shards
    crawl_id, crawl_meta = _resolve_cc_crawl(session, pinned_crawl_id)
    warc_paths, cc_manifest_url, cc_manifest_sha256 = _fetch_warc_parquet_paths(session, crawl_id)
    selected_shards = _choose_strided_shards(
        warc_paths,
        args.num_shards,
        mode=args.shard_sampling,
        seed=args.seed,
    )
    exclude_private_suffix = not args.include_private_suffix
    use_bucket_caps = not args.disable_bucket_caps

    # 2. Fetch and verify pinned Tranco list ID (no silent fallback to latest)
    tranco_df, tranco_list_id, tranco_perm_url, tranco_verification = _fetch_tranco_pool(
        session, args.tranco_pool_size, pinned_tranco_id
    )

    # 3. Load read-only dedup sets from PhiUSIIL + Kaggle (all classes)
    existing_canonical_urls, malicious_domains, dedup_stats = _load_existing_dedup_sets()

    tranco_df["reg_domain"] = tranco_df["domain"].map(_registrable_domain)
    tranco_df = tranco_df[~tranco_df["reg_domain"].map(_is_blocked_domain)].copy()
    tranco_df = tranco_df[~tranco_df["reg_domain"].isin(malicious_domains)].copy()
    tranco_df = (
        tranco_df.sort_values("rank", ascending=True)
        .drop_duplicates(subset=["reg_domain"], keep="first")
        .reset_index(drop=True)
    )
    rank_map = dict(zip(tranco_df["reg_domain"], tranco_df["rank"]))
    allowed_domains = set(rank_map.keys())
    if len(allowed_domains) < args.target_domains and not args.allow_partial:
        raise RuntimeError(
            f"Only {len(allowed_domains):,} clean Tranco domains remain after filtering "
            f"(target: {args.target_domains:,}). Increase --tranco-pool-size or pass --allow-partial."
        )

    # 4. Initialize DuckDB, verify Parquet schema BEFORE collecting, then sample deterministically
    con = duckdb.connect(":memory:")
    _load_httpfs(con)
    first_shard_url = f"{CC_DATA_BASE}{selected_shards[0]}"
    verified_schema_cols = _verify_parquet_schema(con, first_shard_url)

    con.execute("CREATE TEMP TABLE allowed_domains (domain VARCHAR PRIMARY KEY)")
    con.register("allowed_df", pd.DataFrame({"domain": sorted(allowed_domains)}))
    con.execute("INSERT INTO allowed_domains SELECT domain FROM allowed_df")

    counters = {
        "shards_planned": len(selected_shards),
        "shards_queried": 0,
        "shards_failed": 0,
        "rows_returned_from_duckdb": 0,
        "rows_accepted_pre_sample": 0,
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
    failed_shards: list[dict[str, str]] = []
    candidates: list[dict] = []
    seed_token = f"|seed={args.seed}"

    # Deterministic randomized sampling inside each shard (no alphabetical/URL-order bias)
    query = """
        WITH filtered AS (
            SELECT
                p.url,
                lower(p.url_host_registered_domain) AS reg_domain,
                p.url_host_registry_suffix,
                p.url_host_private_suffix,
                p.fetch_time,
                p.fetch_status,
                p.content_mime_type,
                hash(p.url || ?) AS rand_key
            FROM read_parquet(?) AS p
            INNER JOIN allowed_domains AS a
                ON lower(p.url_host_registered_domain) = a.domain
            WHERE p.fetch_status = 200
              AND lower(p.content_mime_type) = 'text/html'
              AND (
                  ? = FALSE
                  OR p.url_host_private_suffix IS NULL
                  OR p.url_host_registry_suffix IS NULL
                  OR trim(p.url_host_private_suffix) = ''
                  OR trim(p.url_host_registry_suffix) = ''
                  OR lower(trim(p.url_host_private_suffix)) = lower(trim(p.url_host_registry_suffix))
              )
              AND length(p.url) BETWEEN ? AND ?
              AND NOT regexp_matches(
                  lower(coalesce(p.url_path, '')),
                  '\\.(pdf|jpg|jpeg|png|gif|svg|webp|css|js|json|xml|zip|gz|mp4|mp3|woff2?)$'
              )
        ),
        ranked AS (
            SELECT
                url,
                reg_domain,
                url_host_registry_suffix,
                url_host_private_suffix,
                fetch_time,
                fetch_status,
                content_mime_type,
                rand_key,
                ROW_NUMBER() OVER (PARTITION BY reg_domain ORDER BY rand_key) AS domain_rn
            FROM filtered
        )
        SELECT url, reg_domain, url_host_registry_suffix, url_host_private_suffix, fetch_time, fetch_status, content_mime_type
        FROM ranked
        WHERE domain_rn <= ?
        ORDER BY rand_key
        LIMIT ?
    """

    for idx, rel_path in enumerate(selected_shards):
        if idx > 0 and args.shard_delay_seconds > 0:
            time.sleep(args.shard_delay_seconds)
        shard_url = f"{CC_DATA_BASE}{rel_path}"
        try:
            rows = con.execute(
                query,
                [
                    seed_token,
                    shard_url,
                    exclude_private_suffix,
                    MIN_URL_LEN,
                    MAX_URL_LEN,
                    args.per_domain_oversample,
                    args.max_rows_per_shard,
                ],
            ).fetchall()
        except Exception as exc:
            counters["shards_failed"] += 1
            failed_shards.append({"shard": rel_path, "error": str(exc)})
            print(f"[WARN] Shard unavailable ({rel_path}): {exc}")
            if counters["shards_failed"] > args.max_failed_shards:
                con.close()
                raise RuntimeError(
                    f"Aborting: {counters['shards_failed']} shards failed "
                    f"(limit --max-failed-shards={args.max_failed_shards}). "
                    f"Last error ({rel_path}): {exc}"
                ) from exc
            continue

        counters["shards_queried"] += 1
        counters["rows_returned_from_duckdb"] += len(rows)

        for raw_url, reg_dom, registry_suffix, private_suffix, fetch_time, fetch_status, mime_type in rows:
            rec = _validate_candidate_row(
                str(raw_url or "").strip(),
                str(reg_dom or "").lower().rstrip("."),
                allowed_domains,
                existing_canonical_urls,
                malicious_domains,
                counters,
                private_suffix=private_suffix,
                registry_suffix=registry_suffix,
                exclude_private_suffix=exclude_private_suffix,
            )
            if rec is None:
                continue
            rec["cc_fetch_time"] = fetch_time.isoformat() if hasattr(fetch_time, "isoformat") else str(fetch_time or "")
            rec["fetch_status"] = int(fetch_status)
            rec["content_mime_type"] = str(mime_type or "").lower()
            rec["tranco_rank"] = int(rank_map[rec["registrable_domain"]])
            candidates.append(rec)
            counters["rows_accepted_pre_sample"] += 1

    con.close()

    if counters["shards_queried"] == 0:
        raise RuntimeError(
            f"Zero shards could be queried successfully ({len(failed_shards)} failed). "
            f"Sample failure: {failed_shards[0] if failed_shards else 'unknown'}"
        )

    # 5. Two-pass domain-stratified sampling with soft global bucket caps
    sampled_df, selection_stats = _stratified_select(
        candidates=candidates,
        target_domains=args.target_domains,
        target_max_urls=args.target_max_urls,
        max_per_domain=args.max_per_domain,
        seed=args.seed,
        use_bucket_caps=use_bucket_caps,
    )
    if sampled_df.empty:
        raise RuntimeError(
            f"No URLs survived filtering and sampling "
            f"(returned={counters['rows_returned_from_duckdb']:,}, "
            f"failed_shards={counters['shards_failed']}). Filter counters: {counters}"
        )

    unique_domains_got = int(sampled_df["registrable_domain"].nunique())
    max_per_dom_got = int(sampled_df["registrable_domain"].value_counts().max())
    if max_per_dom_got > args.max_per_domain:
        raise RuntimeError(
            f"Internal sampling invariant violated: domain exceeded max_per_domain "
            f"({max_per_dom_got} > {args.max_per_domain})."
        )
    if (len(sampled_df) < args.target_min_urls or unique_domains_got < args.target_domains) and not args.allow_partial:
        raise RuntimeError(
            f"Insufficient samples collected: got {len(sampled_df):,} URLs across "
            f"{unique_domains_got:,} unique domains (required >= {args.target_min_urls:,} URLs "
            f"and {args.target_domains:,} unique domains). Increase --num-shards or "
            f"--max-rows-per-shard, or pass --allow-partial to save anyway. "
            f"Filter counters: {counters}"
        )

    collected_at = datetime.now(timezone.utc).isoformat()
    sampled_df["label"] = 0
    sampled_df["source_dataset"] = "commoncrawl_tranco"
    sampled_df["cc_crawl_id"] = crawl_id
    sampled_df["tranco_list_id"] = tranco_list_id
    sampled_df["collected_at"] = collected_at
    sampled_df = sampled_df[OUTPUT_COLUMNS].copy()

    # 6. Write CSV + provenance manifest
    out_csv = Path(args.output_csv)
    out_manifest = Path(args.manifest_json)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    sampled_df.to_csv(out_csv, index=False, encoding="utf-8")

    validation = _build_validation_report(
        sampled_df,
        target_domains=args.target_domains,
        target_min_urls=args.target_min_urls,
        target_max_urls=args.target_max_urls,
        max_per_domain=args.max_per_domain,
        selection_stats=selection_stats,
    )
    manifest = {
        "pipeline": "collect_cc_tranco",
        "started_at": started_at,
        "completed_at": collected_at,
        "random_seed": args.seed,
        "duckdb_version": duckdb_version,
        "cc_crawl_id": crawl_id,
        "cc_crawl_meta": crawl_meta,
        "collinfo_url": COLLINFO_URL,
        "cc_parquet_manifest_url": cc_manifest_url,
        "cc_parquet_manifest_sha256": cc_manifest_sha256,
        "verified_parquet_columns": verified_schema_cols,
        "total_warc_shards_available": len(warc_paths),
        "shard_sampling_mode": args.shard_sampling,
        "exclude_private_suffix": exclude_private_suffix,
        "shards_used": selected_shards,
        "failed_shards": failed_shards,
        "tranco_list_id": tranco_list_id,
        "tranco_permanent_url": tranco_perm_url,
        "tranco_verification": tranco_verification,
        "tranco_pool_size": args.tranco_pool_size,
        "tranco_domains_after_hygiene": len(allowed_domains),
        "target_unique_domains": args.target_domains,
        "target_min_urls": args.target_min_urls,
        "target_max_urls": args.target_max_urls,
        "max_urls_per_domain": args.max_per_domain,
        "per_domain_oversample_per_shard": args.per_domain_oversample,
        "intra_shard_sampling": "deterministic hash(url || seed) + per-domain ROW_NUMBER()",
        "selection_stats": selection_stats,
        "html_only_exclude_pdfs": True,
        "allow_partial": bool(args.allow_partial),
        "dedup_source_stats": dedup_stats,
        "filter_counters": counters,
        "validation": validation,
        "output_csv": str(out_csv.as_posix()),
        "output_csv_sha256": _sha256_file(out_csv),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[CC+Tranco] Saved {len(sampled_df):,} URLs across {validation['unique_domains']:,} domains -> {out_csv}")
    print(f"[CC+Tranco] Manifest -> {out_manifest}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Common Crawl Parquet + Tranco legitimate URL collector.")
    parser.add_argument("--execute", action="store_true", help="Actually run collection (default is dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Print execution plan without network calls.")
    parser.add_argument("--crawl-id", default=None, help="REQUIRED for --execute: exact pinned Common Crawl ID (e.g., CC-MAIN-2026-17).")
    parser.add_argument("--tranco-list-id", default=None, help="REQUIRED for --execute: exact pinned Tranco List ID.")
    parser.add_argument("--tranco-pool-size", type=int, default=TRANCO_POOL_SIZE)
    parser.add_argument("--target-domains", type=int, default=TARGET_UNIQUE_DOMAINS)
    parser.add_argument("--target-min-urls", type=int, default=TARGET_MIN_URLS)
    parser.add_argument("--target-max-urls", type=int, default=TARGET_MAX_URLS)
    parser.add_argument("--max-per-domain", type=int, default=MAX_URLS_PER_DOMAIN)
    parser.add_argument("--per-domain-oversample", type=int, default=MAX_URLS_PER_DOMAIN * DEFAULT_PER_DOMAIN_OVERSAMPLE_MULTIPLIER)
    parser.add_argument("--num-shards", type=int, default=DEFAULT_NUM_SHARDS)
    parser.add_argument("--shard-sampling", choices=("midpoint", "seeded"), default="midpoint", help="Evenly distributed bin sampling mode across shards.")
    parser.add_argument("--include-private-suffix", action="store_true", help="Do not exclude rows with non-null url_host_private_suffix (default excludes them).")
    parser.add_argument("--disable-bucket-caps", action="store_true", help="Disable two-pass soft global URL bucket caps.")
    parser.add_argument("--max-rows-per-shard", type=int, default=50_000)
    parser.add_argument("--max-failed-shards", type=int, default=DEFAULT_MAX_FAILED_SHARDS)
    parser.add_argument("--shard-delay-seconds", type=float, default=DEFAULT_SHARD_DELAY_SECONDS)
    parser.add_argument("--allow-partial", action="store_true", help="Allow saving fewer rows/domains than targets.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output-csv", default=str(DEFAULT_OUTPUT_CSV))
    parser.add_argument("--manifest-json", default=str(DEFAULT_MANIFEST_JSON))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.execute and not args.dry_run:
        run_collection(args)
    else:
        _print_dry_run_plan(args)


if __name__ == "__main__":
    main()
