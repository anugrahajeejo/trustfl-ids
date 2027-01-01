"""Shared URL feature extraction module for TrustFL-IDS phishing detection.

Single source of truth imported by both phishing training pipelines and (in later
steps) live inference so training and serving feature calculations stay identical.

Extractor notes (`EXTRACTOR_VERSION = "v2_scheme_free"`):
  - Uses raw URL strings ONLY (no webpage-derived features).
  - Returns all 20 legacy feature names so `has_https` remains available for advisory indicators.
  - Excludes `has_https` from `MODEL_FEATURE_NAMES` (19 model input features) due to opposite
    scheme biases across PhiUSIIL (100% legit = https) and Kaggle (0.5% benign = https).
  - Strips the URL scheme before length, digit_ratio, special_char_ratio, and keyword counting
    so Kaggle URLs missing `http(s)://` are treated consistently with scheme-prefixed URLs.
  - `special_char_ratio` = count of non-alphanumeric chars excluding '.' and '/' divided by
    scheme-free URL length (prevents fixed '://', domain dots, and path slashes from inflating
    short legitimate URLs).
"""

import math
import re
from urllib.parse import urlparse

EXTRACTOR_VERSION = "v2_scheme_free"

# Reuses TrustFL-IDS phishing_detector.py wordlists & feature interface conventions
SUSPICIOUS_WORDS = (
    "login", "verify", "secure", "account", "update", "bank", "signin", "confirm",
    "password", "paypal", "apple", "amazon", "support", "suspend", "free", "bonus",
    "wallet", "webscr", "otp", "kyc",
)
SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "rb.gy")
RISKY_TLDS = (".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip", ".click", ".buzz")

# Built-in multi-part public suffix set (avoids adding external tldextract dependency)
MULTIPART_SUFFIXES = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk",
    "com.au", "net.au", "org.au",
    "co.in", "org.in", "net.in", "ac.in", "gov.in",
    "com.br", "org.br", "net.br",
    "com.mx", "co.jp", "ne.jp", "or.jp",
    "co.za", "co.nz", "com.cn", "com.tw", "com.sg", "com.hk",
    "com.tr", "com.ar", "co.kr", "com.ua", "co.id", "com.ph",
    "com.my", "com.vn", "com.pk", "com.eg", "co.il", "com.pl",
})

# Exact 20 feature names preserved from src/multi_threat/phishing_detector.py
ALL_FEATURE_NAMES = [
    "url_length",
    "hostname_length",
    "path_length",
    "query_param_count",
    "dot_count",
    "hyphen_count",
    "underscore_count",
    "at_symbol_count",
    "double_slash_in_path",
    "digit_ratio",
    "special_char_ratio",
    "has_https",
    "has_ip_host",
    "has_port",
    "subdomain_depth",
    "suspicious_keyword_count",
    "is_shortener",
    "has_risky_tld",
    "url_entropy",
    "has_punycode",
]

ADVISORY_ONLY_FEATURES = ["has_https"]
MODEL_FEATURE_NAMES = [f for f in ALL_FEATURE_NAMES if f not in ADVISORY_ONLY_FEATURES]

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_IPV4_RE = re.compile(r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq: dict[str, int] = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def _is_valid_ipv4(host: str) -> bool:
    match = _IPV4_RE.fullmatch(host)
    if not match:
        return False
    return all(0 <= int(octet) <= 255 for octet in match.groups())


def _safe_parse_url(url: str):
    raw = (url or "").strip()
    has_scheme = bool(_SCHEME_RE.match(raw))
    candidate = raw if has_scheme else f"http://{raw}"
    try:
        parsed = urlparse(candidate)
    except ValueError:
        # Malformed bracketed IPv6 or authority component
        return raw, has_scheme, None, "", "", "", None

    try:
        host = (parsed.hostname or "").lower().rstrip(".")
    except ValueError:
        host = ""

    try:
        port = parsed.port
    except ValueError:
        port = None

    path = parsed.path or ""
    query = parsed.query or ""
    return raw, has_scheme, parsed, host, path, query, port


def _registrable_domain(host: str) -> str:
    """Return normalized registrable domain for grouping (strips www., respects multipart suffixes)."""
    clean = (host or "").lower().rstrip(".")
    if clean.startswith("www."):
        clean = clean[4:]
    if not clean:
        return "__empty__"
    if _is_valid_ipv4(clean):
        return clean
    parts = [p for p in clean.split(".") if p]
    if len(parts) <= 2:
        return clean
    if len(parts) >= 3 and ".".join(parts[-2:]) in MULTIPART_SUFFIXES:
        return ".".join(parts[-3:])
    return ".".join(parts[-2:])


def _subdomain_depth(host: str, is_ip: bool) -> int:
    if not host or is_ip:
        return 0
    parts = [p for p in host.split(".") if p]
    base_labels = 3 if len(parts) >= 3 and ".".join(parts[-2:]) in MULTIPART_SUFFIXES else 2
    return max(len(parts) - base_labels, 0)


def _canonical_url_key(url: str) -> tuple[str, str]:
    """Return (canonical_key, registrable_domain) ignoring scheme, leading www., case, and trailing '/'."""
    raw, _, _, host, path, query, _ = _safe_parse_url(url)
    host_norm = host[4:] if host.startswith("www.") else host
    path_norm = path.rstrip("/") if path not in ("", "/") else ""
    canonical = f"{host_norm}{path_norm}"
    if query:
        canonical = f"{canonical}?{query}"
    if not canonical:
        canonical = raw.lower().rstrip("/")
    return canonical, _registrable_domain(host)


def extract_url_features(url: str) -> dict[str, float]:
    """Extract corrected 20 URL-only features (keeps `has_https` for advisory use only)."""
    raw, has_scheme, parsed, host, path, query, port = _safe_parse_url(url)
    without_scheme = _SCHEME_RE.sub("", raw).strip() if has_scheme else raw
    low_no_scheme = without_scheme.lower()

    is_ip = _is_valid_ipv4(host)
    sub_depth = _subdomain_depth(host, is_ip)

    # Whole-token matching eliminates substring false positives (e.g. "freedom", "southbank")
    tokens = set(_TOKEN_RE.findall(low_no_scheme))
    kw_count = sum(1 for word in SUSPICIOUS_WORDS if word in tokens)

    # Exact domain or subdomain-boundary match (prevents "t.co" matching "microsoft.com")
    is_shortener = 1 if any(host == s or host.endswith(f".{s}") for s in SHORTENERS) else 0
    has_risky_tld = 1 if any(host.endswith(t) for t in RISKY_TLDS) else 0
    has_port = 1 if port not in (None, 80, 443) else 0
    has_https = 1 if (parsed is not None and has_scheme and parsed.scheme.lower() == "https") else 0

    n = max(len(without_scheme), 1)
    digits = sum(ch.isdigit() for ch in without_scheme)
    # Excludes scheme prefix plus standard '.' and '/' separators
    specials = sum(not ch.isalnum() and ch not in (".", "/") for ch in without_scheme)

    return {
        "url_length": float(len(without_scheme)),
        "hostname_length": float(len(host)),
        "path_length": float(len(path)),
        "query_param_count": float(len([p for p in query.split("&") if p])),
        "dot_count": float(without_scheme.count(".")),
        "hyphen_count": float(host.count("-")),
        "underscore_count": float(without_scheme.count("_")),
        "at_symbol_count": float(without_scheme.count("@")),
        "double_slash_in_path": float(1 if "//" in path else 0),
        "digit_ratio": float(digits / n),
        "special_char_ratio": float(specials / n),
        "has_https": float(has_https),
        "has_ip_host": float(1 if is_ip else 0),
        "has_port": float(has_port),
        "subdomain_depth": float(sub_depth),
        "suspicious_keyword_count": float(kw_count),
        "is_shortener": float(is_shortener),
        "has_risky_tld": float(has_risky_tld),
        "url_entropy": float(_shannon_entropy(without_scheme)),
        "has_punycode": float(1 if "xn--" in host else 0),
    }


__all__ = [
    "EXTRACTOR_VERSION",
    "SUSPICIOUS_WORDS",
    "SHORTENERS",
    "RISKY_TLDS",
    "MULTIPART_SUFFIXES",
    "ALL_FEATURE_NAMES",
    "ADVISORY_ONLY_FEATURES",
    "MODEL_FEATURE_NAMES",
    "_SCHEME_RE",
    "_IPV4_RE",
    "_TOKEN_RE",
    "_shannon_entropy",
    "_is_valid_ipv4",
    "_safe_parse_url",
    "_registrable_domain",
    "_subdomain_depth",
    "_canonical_url_key",
    "extract_url_features",
]
