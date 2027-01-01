"""Standalone real-dataset phishing URL training pipeline (candidate model only).

Loads:
  - data/phishing/PhiUSIIL_Phishing_URL_Dataset.csv  (label=1 legit -> 0, label=0 phishing -> 1)
  - data/phishing/malicious_phish.csv                (benign -> 0, phishing -> 1; excludes defacement/malware)

Outputs (does NOT overwrite the live synthetic baseline):
  - models/multi_threat/phishing_rf_real_candidate.joblib
  - results/multi_threat/phishing_real_candidate_metrics.json

Extractor notes:
  - Uses raw URL strings ONLY (no webpage-derived PhiUSIIL columns).
  - Returns all 20 legacy feature names so `has_https` remains available for advisory indicators.
  - Excludes `has_https` from `MODEL_FEATURE_NAMES` (19 model input features) due to opposite
    scheme biases across PhiUSIIL (100% legit = https) and Kaggle (0.5% benign = https).
  - Strips the URL scheme before length, digit_ratio, special_char_ratio, and keyword counting
    so Kaggle URLs missing `http(s)://` are treated consistently with scheme-prefixed URLs.
  - `special_char_ratio` = count of non-alphanumeric chars excluding '.' and '/' divided by
    scheme-free URL length (prevents fixed '://', domain dots, and path slashes from inflating
    short legitimate URLs).
"""

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
PHIUSIIL_CSV = ROOT / "data" / "phishing" / "PhiUSIIL_Phishing_URL_Dataset.csv"
KAGGLE_CSV = ROOT / "data" / "phishing" / "malicious_phish.csv"
MODEL_OUT = ROOT / "models" / "multi_threat" / "phishing_rf_real_candidate.joblib"
METRICS_OUT = ROOT / "results" / "multi_threat" / "phishing_real_candidate_metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.25
N_ESTIMATORS = 150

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


def _resolve_label_conflicts(df: pd.DataFrame, key_col: str, label_col: str = "label") -> tuple[pd.DataFrame, list[dict]]:
    """Deterministically drop rows whose key has conflicting labels (conservative hygiene)."""
    nunique = df.groupby(key_col)[label_col].nunique()
    conflict_keys = sorted(nunique[nunique > 1].index.tolist())
    details: list[dict] = []
    if conflict_keys:
        c_df = df[df[key_col].isin(conflict_keys)]
        for key in conflict_keys:
            sub = c_df[c_df[key_col] == key]
            details.append({
                "key": key,
                "label_counts": {str(k): int(v) for k, v in sub[label_col].value_counts().sort_index().items()},
                "sources": sorted(sub["source_dataset"].unique().tolist()),
                "resolution": "dropped_ambiguous_conflict",
            })
        df = df[~df[key_col].isin(conflict_keys)].copy()
    return df, details


def load_and_clean_datasets() -> tuple[pd.DataFrame, dict]:
    if not PHIUSIIL_CSV.exists():
        raise FileNotFoundError(f"Missing PhiUSIIL dataset: {PHIUSIIL_CSV}")
    if not KAGGLE_CSV.exists():
        raise FileNotFoundError(f"Missing Kaggle dataset: {KAGGLE_CSV}")

    # 1. Load PhiUSIIL (raw URL + label ONLY; no webpage-derived columns)
    phi_raw = pd.read_csv(PHIUSIIL_CSV, usecols=["URL", "label"])
    phi_raw_rows = int(len(phi_raw))
    phi_null_or_empty = int(phi_raw["URL"].isna().sum() + phi_raw["URL"].fillna("").astype(str).str.strip().eq("").sum())
    phi_df = phi_raw.dropna(subset=["URL", "label"]).copy()
    phi_df["url"] = phi_df["URL"].astype(str).str.strip()
    phi_df = phi_df[phi_df["url"] != ""].copy()
    phi_df["original_label"] = phi_df["label"].astype(int)
    if not set(phi_df["original_label"].unique()).issubset({0, 1}):
        raise ValueError(f"Unexpected PhiUSIIL labels: {phi_df['original_label'].unique()}")
    # Invert PhiUSIIL convention: 1=legitimate -> 0, 0=phishing -> 1
    phi_df["label"] = 1 - phi_df["original_label"]
    phi_df["source_dataset"] = "phiusiil"
    phi_df = phi_df[["url", "label", "source_dataset", "original_label"]]

    # 2. Load Kaggle Malicious URLs (benign=0, phishing=1; exclude defacement & malware)
    kag_raw = pd.read_csv(KAGGLE_CSV, usecols=["url", "type"])
    kag_raw_rows = int(len(kag_raw))
    kag_type_counts = {str(k): int(v) for k, v in kag_raw["type"].value_counts(dropna=False).items()}
    kag_df = kag_raw[kag_raw["type"].isin(["benign", "phishing"])].copy()
    kag_null_or_empty = int(kag_df["url"].isna().sum() + kag_df["url"].fillna("").astype(str).str.strip().eq("").sum())
    kag_df = kag_df.dropna(subset=["url"]).copy()
    kag_df["url"] = kag_df["url"].astype(str).str.strip()
    kag_df = kag_df[kag_df["url"] != ""].copy()
    kag_df["original_label"] = kag_df["type"].astype(str)
    kag_df["label"] = kag_df["original_label"].map({"benign": 0, "phishing": 1}).astype(int)
    kag_df["source_dataset"] = "kaggle_malicious_urls"
    kag_df = kag_df[["url", "label", "source_dataset", "original_label"]]

    # Resolve exact raw URL conflicts in Kaggle deterministically (drops ambiguous rows & logs all)
    kag_df, kag_exact_conflicts = _resolve_label_conflicts(kag_df, key_col="url", label_col="label")
    phi_df, phi_exact_conflicts = _resolve_label_conflicts(phi_df, key_col="url", label_col="label")

    # Deduplicate exact raw URLs within each dataset
    phi_before_exact = len(phi_df)
    phi_df = phi_df.sort_values("url").drop_duplicates(subset=["url"], keep="first").copy()
    phi_exact_dups_removed = int(phi_before_exact - len(phi_df))

    kag_before_exact = len(kag_df)
    kag_df = kag_df.sort_values("url").drop_duplicates(subset=["url"], keep="first").copy()
    kag_exact_dups_removed = int(kag_before_exact - len(kag_df))

    # Combine with deterministic source ordering (PhiUSIIL preferred on canonical duplicates)
    combined = pd.concat([phi_df, kag_df], ignore_index=True)
    canon_pairs = combined["url"].map(_canonical_url_key)
    combined["canonical_key"] = [p[0] for p in canon_pairs]
    combined["domain"] = [p[1] for p in canon_pairs]

    # Resolve canonical URL conflicts deterministically (intra- or cross-dataset)
    combined, canonical_conflicts = _resolve_label_conflicts(combined, key_col="canonical_key", label_col="label")

    # Deduplicate canonical URLs (deterministic: PhiUSIIL first, then lexicographical raw URL)
    combined["_src_order"] = combined["source_dataset"].map({"phiusiil": 0, "kaggle_malicious_urls": 1})
    before_canon_dedup = len(combined)
    combined = (
        combined.sort_values(["_src_order", "url"])
        .drop_duplicates(subset=["canonical_key"], keep="first")
        .drop(columns=["_src_order"])
        .reset_index(drop=True)
    )
    canonical_dups_removed = int(before_canon_dedup - len(combined))

    cleaning_report = {
        "phiusiil_raw_rows": phi_raw_rows,
        "phiusiil_empty_or_null_urls": phi_null_or_empty,
        "phiusiil_exact_conflicts": phi_exact_conflicts,
        "phiusiil_exact_dups_removed": phi_exact_dups_removed,
        "kaggle_raw_rows": kag_raw_rows,
        "kaggle_raw_type_counts": kag_type_counts,
        "kaggle_excluded_defacement_malware_rows": int(
            kag_raw_rows - kag_type_counts.get("benign", 0) - kag_type_counts.get("phishing", 0)
        ),
        "kaggle_empty_or_null_urls": kag_null_or_empty,
        "kaggle_exact_conflicts_count": len(kag_exact_conflicts),
        "kaggle_exact_conflicts": kag_exact_conflicts,
        "kaggle_exact_dups_removed": kag_exact_dups_removed,
        "canonical_conflicts_dropped_count": len(canonical_conflicts),
        "canonical_conflicts_sample": canonical_conflicts[:20],
        "canonical_dups_removed_within_and_across_datasets": canonical_dups_removed,
        "final_clean_rows": int(len(combined)),
        "conflict_resolution_policy": (
            "Any exact or canonical URL with conflicting benign/phishing labels is dropped "
            "deterministically so ambiguous URLs cannot contaminate train or test."
        ),
        "dedup_priority_policy": "On identical canonical URLs, PhiUSIIL entry is retained deterministically.",
    }
    return combined, cleaning_report


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    return {
        "records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "roc_auc": roc_auc,
        "confusion_matrix": cm.tolist(),
    }


def train_candidate() -> dict:
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)

    df, cleaning_report = load_and_clean_datasets()
    y = df["label"].to_numpy(dtype=np.int64)
    groups = df["domain"].to_numpy()

    # Extract all 20 features (keep `has_https` separate as advisory-only)
    extracted = [extract_url_features(u) for u in df["url"].tolist()]
    X = np.array([[row[k] for k in MODEL_FEATURE_NAMES] for row in extracted], dtype=np.float32)

    # Domain-grouped train/test split (prevents same-domain leakage)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    train_domains = set(groups[train_idx].tolist())
    test_domains = set(groups[test_idx].tolist())
    domain_overlap = train_domains & test_domains
    assert len(domain_overlap) == 0, f"Domain leakage detected: {len(domain_overlap)} overlapping domains"

    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)
    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(np.int64)

    overall_metrics = _binary_metrics(y_test, y_pred, y_prob)

    # Per-source held-out evaluation breakdown
    test_df = df.iloc[test_idx]
    per_source_test = {}
    for src_name in sorted(test_df["source_dataset"].unique().tolist()):
        mask = (test_df["source_dataset"] == src_name).to_numpy()
        per_source_test[src_name] = _binary_metrics(y_test[mask], y_pred[mask], y_prob[mask])

    train_df = df.iloc[train_idx]
    dataset_contribution = {
        "overall": {k: int(v) for k, v in df["source_dataset"].value_counts().sort_index().items()},
        "train": {k: int(v) for k, v in train_df["source_dataset"].value_counts().sort_index().items()},
        "test": {k: int(v) for k, v in test_df["source_dataset"].value_counts().sort_index().items()},
    }
    class_distribution = {
        "overall": {"legitimate_0": int((y == 0).sum()), "phishing_1": int((y == 1).sum())},
        "train": {"legitimate_0": int((y_train == 0).sum()), "phishing_1": int((y_train == 1).sum())},
        "test": {"legitimate_0": int((y_test == 0).sum()), "phishing_1": int((y_test == 1).sum())},
    }
    split_report = {
        "strategy": "GroupShuffleSplit",
        "group_key": "registrable_domain",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_records": int(len(train_idx)),
        "test_records": int(len(test_idx)),
        "unique_domains_total": int(df["domain"].nunique()),
        "unique_domains_train": int(len(train_domains)),
        "unique_domains_test": int(len(test_domains)),
        "overlapping_domains_count": int(len(domain_overlap)),
    }
    training_config = {
        "estimator": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "threshold": 0.5,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    provenance = {
        "phiusiil": {
            "file": str(PHIUSIIL_CSV.relative_to(ROOT).as_posix()),
            "label_mapping": "original 1 (legitimate) -> 0, original 0 (phishing) -> 1",
            "columns_used": ["URL", "label"],
        },
        "kaggle_malicious_urls": {
            "file": str(KAGGLE_CSV.relative_to(ROOT).as_posix()),
            "label_mapping": "benign -> 0, phishing -> 1 (defacement and malware excluded)",
            "columns_used": ["url", "type"],
        },
    }
    feature_importances = {
        name: float(imp)
        for name, imp in sorted(zip(MODEL_FEATURE_NAMES, clf.feature_importances_), key=lambda kv: kv[1], reverse=True)
    }

    bundle = {
        "model": clf,
        "feature_names": MODEL_FEATURE_NAMES,
        "all_feature_names": ALL_FEATURE_NAMES,
        "advisory_only_features": ADVISORY_ONLY_FEATURES,
        "source": "real_public_datasets_candidate",
        "dataset_provenance": provenance,
        "training_config": training_config,
        "split_report": split_report,
    }
    joblib.dump(bundle, MODEL_OUT)

    metrics_doc = {
        "module": "phishing_detection_candidate",
        "source": "real_public_datasets_candidate",
        "note": (
            "Candidate model trained on combined PhiUSIIL + Kaggle (benign/phishing only) raw URLs "
            "with `has_https` excluded from model input and domain-grouped splitting. Not yet integrated "
            "into the live scanner."
        ),
        "all_feature_names": ALL_FEATURE_NAMES,
        "model_feature_names": MODEL_FEATURE_NAMES,
        "excluded_model_features": ADVISORY_ONLY_FEATURES,
        "special_char_ratio_definition": (
            "count(non-alphanumeric chars excluding '.' and '/') / max(len(scheme_free_url), 1)"
        ),
        "training_config": training_config,
        "dataset_provenance": provenance,
        "cleaning_report": cleaning_report,
        "split_report": split_report,
        "class_distribution": class_distribution,
        "dataset_contribution": dataset_contribution,
        "test_metrics": overall_metrics,
        "per_source_test_metrics": per_source_test,
        "feature_importances": feature_importances,
        "model_path": str(MODEL_OUT.relative_to(ROOT).as_posix()),
    }
    METRICS_OUT.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")

    print(
        f"[Phishing Candidate] train={len(train_idx):,} test={len(test_idx):,} "
        f"overlap_domains={len(domain_overlap)} "
        f"acc={overall_metrics['accuracy']:.4f} prec={overall_metrics['precision']:.4f} "
        f"rec={overall_metrics['recall']:.4f} f1={overall_metrics['f1_score']:.4f} "
        f"fpr={overall_metrics['fpr']:.4f} roc_auc={overall_metrics['roc_auc']:.4f}"
    )
    print(f"Saved candidate model to {MODEL_OUT}")
    print(f"Saved candidate metrics to {METRICS_OUT}")
    return metrics_doc


if __name__ == "__main__":
    train_candidate()
