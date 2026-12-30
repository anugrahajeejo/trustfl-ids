"""Phishing URL Detection Module with real lexical/structural feature extraction.
Automatically trains on data/phishing/phishing.csv if present (columns: url, label);
otherwise builds a clearly labeled synthetic demo baseline for end-to-end API testing."""

import json
import math
from pathlib import Path
import re
from urllib.parse import urlparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "phishing" / "phishing.csv"
MODEL_PATH = ROOT / "models" / "multi_threat" / "phishing_rf.joblib"
METRICS_PATH = ROOT / "results" / "multi_threat" / "phishing_metrics.json"

SUSPICIOUS_WORDS = (
    "login", "verify", "secure", "account", "update", "bank", "signin", "confirm",
    "password", "paypal", "apple", "amazon", "support", "suspend", "free", "bonus",
    "wallet", "webscr", "otp", "kyc",
)
SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "rb.gy")
RISKY_TLDS = (".tk", ".ml", ".ga", ".cf", ".gq", ".xyz", ".top", ".zip", ".click", ".buzz")

FEATURE_NAMES = [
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


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def extract_url_features(url: str) -> dict:
    raw = (url or "").strip()
    candidate = raw if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", raw) else f"http://{raw}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    query = parsed.query or ""
    low = raw.lower()

    has_ip = 1 if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", host) else 0
    sub_depth = max(len(host.split(".")) - 2, 0) if host and not has_ip else 0
    kw_count = sum(1 for w in SUSPICIOUS_WORDS if w in low)
    n = max(len(raw), 1)
    digits = sum(c.isdigit() for c in raw)
    specials = sum(not c.isalnum() for c in raw)

    return {
        "url_length": float(len(raw)),
        "hostname_length": float(len(host)),
        "path_length": float(len(path)),
        "query_param_count": float(len([p for p in query.split("&") if p])),
        "dot_count": float(raw.count(".")),
        "hyphen_count": float(host.count("-")),
        "underscore_count": float(raw.count("_")),
        "at_symbol_count": float(raw.count("@")),
        "double_slash_in_path": float(1 if "//" in path else 0),
        "digit_ratio": float(digits / n),
        "special_char_ratio": float(specials / n),
        "has_https": float(1 if parsed.scheme == "https" else 0),
        "has_ip_host": float(has_ip),
        "has_port": float(1 if parsed.port not in (None, 80, 443) else 0),
        "subdomain_depth": float(sub_depth),
        "suspicious_keyword_count": float(kw_count),
        "is_shortener": float(1 if any(s in host for s in SHORTENERS) else 0),
        "has_risky_tld": float(1 if any(host.endswith(t) for t in RISKY_TLDS) else 0),
        "url_entropy": float(_shannon_entropy(raw)),
        "has_punycode": float(1 if "xn--" in host else 0),
    }


def _generate_synthetic_demo_urls(n: int = 2400, seed: int = 42):
    rng = np.random.default_rng(seed)
    legit_domains = [
        "google.com", "github.com", "microsoft.com", "python.org", "wikipedia.org",
        "stackoverflow.com", "aws.amazon.com", "docs.docker.com", "scmsgroup.org",
        "nature.com", "ieee.org", "fastapi.tiangolo.com", "react.dev", "mongodb.com",
    ]
    legit_paths = [
        "", "/docs", "/about", "/search?q=federated+learning", "/blog/2026/release",
        "/api/v1/status", "/research/papers", "/login", "/dashboard?tab=overview&page=2",
        "/profile/settings?lang=en", "/releases/latest",
    ]
    bad_hosts = [
        "secure-paypal-login.verify-account.tk", "192.168.14.88", "apple-id-confirm.xyz",
        "update-bank-kyc.ml", "signin-microsoft-support.click", "account-suspend-alert.top",
        "bonus-wallet-claim.gq", "xn--pple-43d.com", "bit.ly", "free-gift-otp.buzz",
        "paypal-security-check.ga", "verify-bank-login.cf", "login-amazon-support.xyz",
    ]
    bad_paths = [
        "", "/otp", "/login", "/verify", "/signin", "/account/update",
        "/login/verify?session=983475", "/secure//update.php?token=a9f83b7c",
        "/signin?redirect=http://evil.tk/otp", "/kyc/confirm?id=883746281",
        "/webscr?cmd=login&verify=1", "/confirm?user=admin@bank.com",
    ]

    urls, labels = [], []
    for _ in range(n // 2):
        d = rng.choice(legit_domains)
        p = rng.choice(legit_paths)
        scheme = "https" if rng.random() < 0.90 else "http"
        urls.append(f"{scheme}://{d}{p}")
        labels.append(0)
    for _ in range(n // 2):
        h = rng.choice(bad_hosts)
        p = rng.choice(bad_paths)
        scheme = "http" if rng.random() < 0.78 else "https"
        extra = f":{rng.integers(8000, 9090)}" if rng.random() < 0.18 else ""
        suffix = ""
        if rng.random() < 0.45:
            token = "".join(rng.choice(list("abcdef0123456789"), size=int(rng.integers(4, 12))))
            sep = "&" if "?" in p else "?"
            suffix = f"{sep}ref={token}"
        urls.append(f"{scheme}://{h}{extra}{p}{suffix}")
        labels.append(1)
    return urls, np.array(labels, dtype=np.int64)


def train():
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV)
        urls = df["url"].astype(str).tolist()
        y = df["label"].astype(int).to_numpy()
        source = "real_public_dataset"
    else:
        urls, y = _generate_synthetic_demo_urls()
        source = "synthetic_demo_baseline"

    X = np.array([[extract_url_features(u)[k] for k in FEATURE_NAMES] for u in urls], dtype=np.float32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    clf = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES, "source": source}, MODEL_PATH)
    metrics = {
        "module": "phishing_detection",
        "source": source,
        "note": (
            "Trained on user-supplied CSV dataset."
            if source == "real_public_dataset"
            else "Trained on synthetic demo URL corpus. Place a real CSV (columns: url,label) at data/phishing/phishing.csv and re-run to replace."
        ),
        "train_records": int(len(y_train)),
        "test_records": int(len(y_test)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_pred, zero_division=0)),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[Phishing] source={source} acc={metrics['accuracy']:.4f} f1={metrics['f1_score']:.4f}")
    return metrics


def predict_url(url: str) -> dict:
    if not MODEL_PATH.exists():
        train()
    bundle = joblib.load(MODEL_PATH)
    feats = extract_url_features(url)
    vec = np.array([[feats[k] for k in bundle["feature_names"]]], dtype=np.float32)
    prob = float(bundle["model"].predict_proba(vec)[0][1])

    indicators = []
    if feats["has_ip_host"]:
        indicators.append("Raw IP address used instead of domain name")
    if feats["has_risky_tld"]:
        indicators.append("High-risk top-level domain detected")
    if feats["suspicious_keyword_count"] >= 2:
        indicators.append(f"Multiple phishing keywords ({int(feats['suspicious_keyword_count'])})")
    if not feats["has_https"]:
        indicators.append("Unencrypted HTTP scheme")
    if feats["at_symbol_count"] > 0:
        indicators.append("Contains '@' credential/redirect trick")
    if feats["is_shortener"]:
        indicators.append("URL shortener obscures destination")
    if feats["has_punycode"]:
        indicators.append("Punycode/IDN homograph pattern (xn--)")
    if feats["subdomain_depth"] >= 2:
        indicators.append(f"Deeply nested subdomains ({int(feats['subdomain_depth'])})")
    if feats["has_port"]:
        indicators.append("Non-standard network port specified")

    verdict = "Phishing" if prob >= 0.5 else "Legitimate"
    severity = "critical" if prob >= 0.85 else "warning" if prob >= 0.5 else "info"
    return {
        "threat_type": "phishing",
        "url": url,
        "verdict": verdict,
        "is_threat": bool(prob >= 0.5),
        "confidence": round(prob if prob >= 0.5 else 1.0 - prob, 4),
        "risk_score": round(prob, 4),
        "severity": severity,
        "indicators": indicators,
        "features": feats,
        "model_source": bundle["source"],
    }


if __name__ == "__main__":
    train()
