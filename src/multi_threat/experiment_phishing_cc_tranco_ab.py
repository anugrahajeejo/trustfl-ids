"""Controlled, reproducible A/B experiment: PhiUSIIL+Kaggle vs +Common Crawl+Tranco.

Preserves the active production model (`phishing_rf_real_balanced.joblib`) and all
existing results completely untouched. Saves outputs to separate files:
  - results/multi_threat/phishing_cc_tranco_ab_metrics.json
  - models/multi_threat/phishing_rf_cc_tranco_ab_candidate.joblib (experimental only)

Variants (identical 19 features `v2_scheme_free`, identical RF hyperparams, seed=42):
  A_baseline      : 4-group source-balanced PhiUSIIL + Kaggle (50% legit / 50% phish)
  B1_plus_CC_raw  : A_baseline + cleaned CC+Tranco legitimate URLs (raw addition)
  B2_plus_CC_50_50: Class-balance-controlled 50/50 (CC+Tranco replaces equal shares of
                    kaggle_benign and phiusiil_legitimate in inner training)

Leakage-free protocol:
  1. Exact outer GroupShuffleSplit (test_size=0.25, random_state=42) on registrable_domain
     reproduces the untouched 204,577-row PK outer test set.
  2. CC+Tranco is cleaned conservatively, deduplicated against PK canonical URLs, and
     restricted to domains disjoint from ALL PhiUSIIL + Kaggle domains.
  3. CC+Tranco gets its own outer GroupShuffleSplit (test_size=0.25, random_state=42).
  4. Threshold calibration runs strictly on a domain-grouped inner validation split
     carved from OUTER TRAIN ONLY (test_size=0.20, random_state=42). Outer test sets
     are NEVER used for sampling, training, or threshold selection.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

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

try:
    from .train_phishing_balanced import (
        JOBLIB_COMPRESS,
        MAX_DEPTH,
        MIN_SAMPLES_LEAF,
        N_ESTIMATORS,
        _undersample_train_groups,
    )
    from .train_phishing_real import (
        RANDOM_STATE,
        ROOT,
        TEST_SIZE,
        load_and_clean_datasets,
    )
    from . import url_features as uf
except ImportError:
    from train_phishing_balanced import (
        JOBLIB_COMPRESS,
        MAX_DEPTH,
        MIN_SAMPLES_LEAF,
        N_ESTIMATORS,
        _undersample_train_groups,
    )
    from train_phishing_real import (
        RANDOM_STATE,
        ROOT,
        TEST_SIZE,
        load_and_clean_datasets,
    )
    import url_features as uf

CC_CSV = ROOT / "data" / "phishing" / "cc_tranco_legit.csv"
CC_MANIFEST = ROOT / "data" / "phishing" / "cc_tranco_manifest.json"
ACTIVE_BALANCED_METRICS = ROOT / "results" / "multi_threat" / "phishing_real_balanced_metrics.json"

METRICS_OUT = ROOT / "results" / "multi_threat" / "phishing_cc_tranco_ab_metrics.json"
CANDIDATE_MODEL_OUT = ROOT / "models" / "multi_threat" / "phishing_rf_cc_tranco_ab_candidate.joblib"

VAL_SIZE = 0.20
THRESHOLD_GRID = [round(0.20 + 0.02 * i, 2) for i in range(31)]  # 0.20..0.80 step 0.02

SPAM_TOKEN_RE = re.compile(
    r"(?<![a-z])(?:casino|poker|slot|slots|bet365|f0rbet|jun88|porn|xxx|hentai|escort|"
    r"viagra|cialis|warez|crack|keygen|torrent|nulled|deepfake|sex|cams|xvideos|xnxx)(?![a-z])",
    re.IGNORECASE,
)
SPAM_DOMAIN_RE = re.compile(
    r"(?:porn|xxx|hentai|sex|casino|poker|slot|f0rbet|jun88|betmgm|bet365|19216811)",
    re.IGNORECASE,
)
OPEN_REDIRECT_RE = re.compile(
    r"(?:/url\?|[?&](?:q|url|redirect|redirect_url|redirect_uri|next|dest|destination|goto|target|returnurl)=https?(?:%3a|:)//)",
    re.IGNORECASE,
)
CHALLENGE_RE = re.compile(
    r"(?:/\.stile/challenge|/cdn-cgi/challenge|/__cf_chl|/captcha-delivery|/bot-check|/challenge-platform)",
    re.IGNORECASE,
)
AUDIT_MULTI_UGC_RE = re.compile(
    r"(?:^|\.)(?:themedia\.jp|thundertix\.com|coremedia\.cloud|dbankcloud\.cn|amazonaws\.com|amazonaws\.com\.cn|rcs-rds\.ro)$|"
    r"^(?:cdn|elb|storage|s3|staging|preview)\.",
    re.IGNORECASE,
)


def clean_cc_tranco(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    counts = {
        "raw_rows": int(len(df)),
        "raw_unique_domains": int(df["registrable_domain"].nunique()),
        "drop_duplicate_url": 0,
        "drop_risky_tld": 0,
        "drop_spam_adult_gambling": 0,
        "drop_open_redirect": 0,
        "drop_challenge_interstitial": 0,
        "drop_non_standard_port": 0,
        "drop_multi_tenant_ugc_audit": 0,
    }
    seen_canon = set()
    keep = np.ones(len(df), dtype=bool)

    for i, row in enumerate(df.itertuples(index=False)):
        url = str(row.url)
        host = str(row.url_host_name).lower()
        dom = str(row.registrable_domain).lower()
        ck = str(row.canonical_key)
        f = uf.extract_url_features(url)

        if ck in seen_canon:
            keep[i] = False
            counts["drop_duplicate_url"] += 1
        elif f["has_risky_tld"] > 0:
            keep[i] = False
            counts["drop_risky_tld"] += 1
        elif SPAM_DOMAIN_RE.search(dom) or SPAM_TOKEN_RE.search(url):
            keep[i] = False
            counts["drop_spam_adult_gambling"] += 1
        elif OPEN_REDIRECT_RE.search(url):
            keep[i] = False
            counts["drop_open_redirect"] += 1
        elif CHALLENGE_RE.search(url):
            keep[i] = False
            counts["drop_challenge_interstitial"] += 1
        elif f["has_port"] > 0:
            keep[i] = False
            counts["drop_non_standard_port"] += 1
        elif AUDIT_MULTI_UGC_RE.search(host) or AUDIT_MULTI_UGC_RE.search(dom):
            keep[i] = False
            counts["drop_multi_tenant_ugc_audit"] += 1
        else:
            seen_canon.add(ck)

    cleaned = df.iloc[keep].copy().reset_index(drop=True)
    counts["kept_rows"] = int(len(cleaned))
    counts["kept_unique_domains"] = int(cleaned["registrable_domain"].nunique())
    counts["total_dropped"] = int(counts["raw_rows"] - counts["kept_rows"])
    counts["kept_urls_with_auth_keywords"] = int(
        cleaned["url"].str.contains(r"login|billing|payment|account", case=False, regex=True).sum()
    )
    return cleaned, counts


def metrics_at(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(np.int64)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else None
    return {
        "records": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": fpr,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def cc_bucket_fpr(cc_df: pd.DataFrame, y_prob: np.ndarray, threshold: float) -> dict:
    preds = y_prob >= threshold
    out = {
        "records": int(len(y_prob)),
        "overall_fpr": float(preds.mean()) if len(preds) else None,
        "false_positives": int(preds.sum()),
        "by_bucket": {},
    }
    for bucket in sorted(cc_df["url_bucket"].unique().tolist()):
        m = (cc_df["url_bucket"] == bucket).to_numpy()
        out["by_bucket"][bucket] = {
            "records": int(m.sum()),
            "fpr": float(preds[m].mean()) if m.sum() else None,
        }
    m_dw = ((cc_df["url_bucket"] == "deep_path") & (cc_df["has_www"] == 1)).to_numpy()
    m_db = ((cc_df["url_bucket"] == "deep_path") & (cc_df["has_www"] == 0)).to_numpy()
    out["deep_path_www_fpr"] = float(preds[m_dw].mean()) if m_dw.sum() else None
    out["deep_path_www_records"] = int(m_dw.sum())
    out["deep_path_bare_fpr"] = float(preds[m_db].mean()) if m_db.sum() else None
    out["deep_path_bare_records"] = int(m_db.sum())
    return out


def calibrate_on_validation(y_val: np.ndarray, p_val: np.ndarray) -> dict:
    grid_rows = []
    for t in THRESHOLD_GRID:
        m = metrics_at(y_val, p_val, t)
        grid_rows.append({"threshold": t, **m})

    best_f1 = max(grid_rows, key=lambda r: (r["f1_score"], r["recall"], -(r["fpr"] or 0.0)))
    le_10 = [r for r in grid_rows if r["fpr"] is not None and r["fpr"] <= 0.10]
    le_15 = [r for r in grid_rows if r["fpr"] is not None and r["fpr"] <= 0.15]
    best_rec_10 = max(le_10, key=lambda r: (r["recall"], r["f1_score"])) if le_10 else None
    best_rec_15 = max(le_15, key=lambda r: (r["recall"], r["f1_score"])) if le_15 else None

    return {
        "best_f1": best_f1,
        "best_recall_fpr_le_10": best_rec_10,
        "best_recall_fpr_le_15": best_rec_15,
        "grid_sample": [r for r in grid_rows if r["threshold"] in (0.30, 0.40, 0.50, 0.56, 0.60, 0.64, 0.70, 0.80)],
    }


def fit_rf(X_tr: np.ndarray, y_tr: np.ndarray) -> tuple[RandomForestClassifier, float]:
    t0 = time.perf_counter()
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_tr, y_tr)
    return clf, time.perf_counter() - t0


def run_experiment() -> dict:
    t_start = time.perf_counter()
    feat_names = uf.MODEL_FEATURE_NAMES

    # 1. Load & clean PhiUSIIL + Kaggle (exact parity with train_phishing_balanced.py)
    print("[1/6] Loading and cleaning PhiUSIIL + Kaggle...", flush=True)
    pk_df, pk_cleaning = load_and_clean_datasets()
    y_pk = pk_df["label"].to_numpy(dtype=np.int64)
    g_pk = pk_df["domain"].to_numpy()
    s_pk = pk_df["source_dataset"].to_numpy()

    print("[2/6] Extracting 19 features for PhiUSIIL + Kaggle...", flush=True)
    pk_extracted = [uf.extract_url_features(u) for u in pk_df["url"].tolist()]
    X_pk = np.array([[row[k] for k in feat_names] for row in pk_extracted], dtype=np.float32)

    # Exact outer split (UNTOUCHED held-out test set)
    outer_split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    pk_outer_tr, pk_outer_te = next(outer_split.split(X_pk, y_pk, groups=g_pk))
    pk_outer_tr_doms = set(g_pk[pk_outer_tr].tolist())
    pk_outer_te_doms = set(g_pk[pk_outer_te].tolist())
    assert not (pk_outer_tr_doms & pk_outer_te_doms)

    X_pk_test, y_pk_test, s_pk_test = X_pk[pk_outer_te], y_pk[pk_outer_te], s_pk[pk_outer_te]

    # Inner domain-grouped validation split (from PK OUTER TRAIN ONLY)
    val_split = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=RANDOM_STATE)
    in_tr_rel, in_val_rel = next(val_split.split(X_pk[pk_outer_tr], y_pk[pk_outer_tr], groups=g_pk[pk_outer_tr]))
    pk_in_tr = pk_outer_tr[in_tr_rel]
    pk_in_val = pk_outer_tr[in_val_rel]

    pk_in_tr_doms = set(g_pk[pk_in_tr].tolist())
    pk_in_val_doms = set(g_pk[pk_in_val].tolist())
    assert not (pk_in_tr_doms & pk_in_val_doms)
    assert not (pk_in_tr_doms & pk_outer_te_doms)
    assert not (pk_in_val_doms & pk_outer_te_doms)

    # 2. Load, verify, clean, and domain-isolate Common Crawl + Tranco
    print("[3/6] Loading, cleaning, and isolating Common Crawl + Tranco...", flush=True)
    cc_manifest = json.loads(CC_MANIFEST.read_text(encoding="utf-8"))
    cc_raw = pd.read_csv(CC_CSV)
    cc_clean, cc_cleaning = clean_cc_tranco(cc_raw)

    pk_canonical = set(pk_df["canonical_key"].tolist())
    pk_mal_domains = set(pk_df.loc[pk_df["label"] == 1, "domain"].tolist())
    dup_canon = cc_clean["canonical_key"].isin(pk_canonical)
    in_pk_mal = cc_clean["registrable_domain"].isin(pk_mal_domains)
    in_pk_te = cc_clean["registrable_domain"].isin(pk_outer_te_doms)
    in_pk_tr = cc_clean["registrable_domain"].isin(pk_outer_tr_doms)

    cc_cleaning["drop_dup_canonical_vs_pk"] = int(dup_canon.sum())
    cc_cleaning["drop_overlap_pk_malicious_domain"] = int((~dup_canon & in_pk_mal).sum())
    cc_cleaning["drop_overlap_pk_outer_test_domain"] = int((~dup_canon & ~in_pk_mal & in_pk_te).sum())
    cc_cleaning["drop_overlap_pk_outer_train_domain"] = int((~dup_canon & ~in_pk_mal & ~in_pk_te & in_pk_tr).sum())

    cc_usable = cc_clean[~(dup_canon | in_pk_mal | in_pk_te | in_pk_tr)].copy().reset_index(drop=True)
    cc_cleaning["usable_rows_disjoint_from_all_pk"] = int(len(cc_usable))
    cc_cleaning["usable_unique_domains_disjoint_from_all_pk"] = int(cc_usable["registrable_domain"].nunique())

    cc_extracted = [uf.extract_url_features(u) for u in cc_usable["url"].tolist()]
    X_cc = np.array([[row[k] for k in feat_names] for row in cc_extracted], dtype=np.float32)
    y_cc = np.zeros(len(cc_usable), dtype=np.int64)
    g_cc = cc_usable["registrable_domain"].to_numpy()

    cc_outer_split = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    cc_outer_tr, cc_outer_te = next(cc_outer_split.split(X_cc, y_cc, groups=g_cc))

    cc_val_split = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE, random_state=RANDOM_STATE)
    cc_in_tr_rel, cc_in_val_rel = next(cc_val_split.split(X_cc[cc_outer_tr], y_cc[cc_outer_tr], groups=g_cc[cc_outer_tr]))
    cc_in_tr = cc_outer_tr[cc_in_tr_rel]
    cc_in_val = cc_outer_tr[cc_in_val_rel]

    # Assert strict pairwise ZERO domain overlap across EVERY split!
    dom_sets = {
        "pk_in_tr": pk_in_tr_doms,
        "pk_in_val": pk_in_val_doms,
        "pk_outer_te": pk_outer_te_doms,
        "cc_in_tr": set(g_cc[cc_in_tr].tolist()),
        "cc_in_val": set(g_cc[cc_in_val].tolist()),
        "cc_outer_te": set(g_cc[cc_outer_te].tolist()),
    }
    overlap_checks = {}
    keys = list(dom_sets.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            ov = len(dom_sets[a] & dom_sets[b])
            overlap_checks[f"{a}_vs_{b}"] = ov
            assert ov == 0, f"Domain leakage between {a} and {b}: {ov}"

    # 3. Build inner-training sets A, B1, B2 (4-group balancing on inner train ONLY)
    bal_local, undersamp_inner = _undersample_train_groups(s_pk[pk_in_tr], y_pk[pk_in_tr], seed=RANDOM_STATE)
    A_idx = pk_in_tr[bal_local]
    X_A, y_A, s_A = X_pk[A_idx], y_pk[A_idx], s_pk[A_idx]

    X_cc_in_tr, y_cc_in_tr = X_cc[cc_in_tr], y_cc[cc_in_tr]
    X_B1 = np.vstack([X_A, X_cc_in_tr])
    y_B1 = np.concatenate([y_A, y_cc_in_tr])

    rng = np.random.default_rng(RANDOM_STATE)
    n_cc = len(y_cc_in_tr)
    drop_each = n_cc // 2
    drop_extra = n_cc - 2 * drop_each
    idx_phish = np.flatnonzero(y_A == 1)
    idx_k0 = np.flatnonzero((y_A == 0) & (s_A == "kaggle_malicious_urls"))
    idx_p0 = np.flatnonzero((y_A == 0) & (s_A == "phiusiil"))
    keep_k0 = rng.choice(idx_k0, size=len(idx_k0) - drop_each - drop_extra, replace=False)
    keep_p0 = rng.choice(idx_p0, size=len(idx_p0) - drop_each, replace=False)
    X_B2 = np.vstack([X_A[idx_phish], X_A[keep_k0], X_A[keep_p0], X_cc_in_tr])
    y_B2 = np.concatenate([y_A[idx_phish], y_A[keep_k0], y_A[keep_p0], y_cc_in_tr])
    assert int((y_B2 == 0).sum()) == int((y_B2 == 1).sum()) == int((y_A == 1).sum())

    X_pk_val, y_pk_val, s_pk_val = X_pk[pk_in_val], y_pk[pk_in_val], s_pk[pk_in_val]
    X_cc_val = X_cc[cc_in_val]
    cc_val_df = cc_usable.iloc[cc_in_val].copy().reset_index(drop=True)
    X_cc_test = X_cc[cc_outer_te]
    cc_test_df = cc_usable.iloc[cc_outer_te].copy().reset_index(drop=True)

    X_comb_val = np.vstack([X_pk_val, X_cc_val])
    y_comb_val = np.concatenate([y_pk_val, np.zeros(len(X_cc_val), dtype=np.int64)])

    # 4. Train A, B1, B2 with identical RF config
    print("[4/6] Training A_baseline, B1_plus_CC_raw, B2_plus_CC_50_50...", flush=True)
    variant_specs = [
        ("A_baseline", X_A, y_A, "PhiUSIIL + Kaggle 4-group balanced (50/50)"),
        ("B1_plus_CC_raw", X_B1, y_B1, "A_baseline + cleaned CC+Tranco legitimate train URLs"),
        ("B2_plus_CC_50_50", X_B2, y_B2, "50/50 class-balance-controlled: CC+Tranco replaces equal shares of kaggle_benign and phiusiil_legitimate"),
    ]
    models = {}
    variants_out = {}
    for name, Xtr, ytr, desc in variant_specs:
        clf, fit_s = fit_rf(Xtr, ytr)
        models[name] = clf
        print(f"  Trained {name} (n={len(ytr):,}) in {fit_s:.2f}s", flush=True)

        # Validation probabilities ONLY for threshold selection
        p_pk_val = clf.predict_proba(X_pk_val)[:, 1]
        p_comb_val = clf.predict_proba(X_comb_val)[:, 1]
        p_cc_val = clf.predict_proba(X_cc_val)[:, 1]

        cal_pk_val = calibrate_on_validation(y_pk_val, p_pk_val)
        cal_comb_val = calibrate_on_validation(y_comb_val, p_comb_val)

        # Untouched outer test evaluation (ONE pass, NO tuning on test)
        p_pk_test = clf.predict_proba(X_pk_test)[:, 1]
        p_cc_test = clf.predict_proba(X_cc_test)[:, 1]

        def _eval_bundle(thr: float) -> dict:
            return {
                "threshold": float(thr),
                "pk_overall": metrics_at(y_pk_test, p_pk_test, thr),
                "kaggle_subset": metrics_at(
                    y_pk_test[s_pk_test == "kaggle_malicious_urls"],
                    p_pk_test[s_pk_test == "kaggle_malicious_urls"],
                    thr,
                ),
                "phiusiil_subset": metrics_at(
                    y_pk_test[s_pk_test == "phiusiil"],
                    p_pk_test[s_pk_test == "phiusiil"],
                    thr,
                ),
                "cc_tranco_legit_test": cc_bucket_fpr(cc_test_df, p_cc_test, thr),
            }

        t_best_f1 = cal_pk_val["best_f1"]["threshold"]
        t_fpr10 = cal_pk_val["best_recall_fpr_le_10"]["threshold"] if cal_pk_val["best_recall_fpr_le_10"] else None
        t_fpr15 = cal_pk_val["best_recall_fpr_le_15"]["threshold"] if cal_pk_val["best_recall_fpr_le_15"] else None
        t_comb_f1 = cal_comb_val["best_f1"]["threshold"]

        variants_out[name] = {
            "description": desc,
            "train_records": int(len(ytr)),
            "train_legitimate": int((ytr == 0).sum()),
            "train_phishing": int((ytr == 1).sum()),
            "train_legit_share": float((ytr == 0).mean()),
            "fit_duration_seconds": round(fit_s, 3),
            "validation_metrics_at_0_60": {
                "pk_val": metrics_at(y_pk_val, p_pk_val, 0.60),
                "cc_val": cc_bucket_fpr(cc_val_df, p_cc_val, 0.60),
                "combined_val": metrics_at(y_comb_val, p_comb_val, 0.60),
            },
            "calibration_pk_val": cal_pk_val,
            "calibration_combined_val": cal_comb_val,
            "test_at_0_50": _eval_bundle(0.50),
            "test_at_0_60": _eval_bundle(0.60),
            "test_at_val_best_f1": _eval_bundle(t_best_f1),
            "test_at_val_fpr_le_10": _eval_bundle(t_fpr10) if t_fpr10 is not None else None,
            "test_at_val_fpr_le_15": _eval_bundle(t_fpr15) if t_fpr15 is not None else None,
            "test_at_combined_val_best_f1": _eval_bundle(t_comb_f1),
            "top_feature_importances": dict(
                sorted(
                    zip(feat_names, [float(v) for v in clf.feature_importances_]),
                    key=lambda kv: kv[1],
                    reverse=True,
                )
            ),
        }

    # 5. Probe URLs (diagnostic comparison only)
    print("[5/6] Running probe URL diagnostics & saving separate artifacts...", flush=True)
    probes = [
        ("LEGIT_KEY", "https://www.bbc.co.uk/news/world"),
        ("LEGIT_KEY", "https://bbc.co.uk/news/world"),
        ("LEGIT_KEY", "https://www.bbc.co.uk"),
        ("LEGIT_KEY", "https://bbc.co.uk"),
        ("LEGIT_KEY", "https://google.com"),
        ("LEGIT_KEY", "https://www.google.com"),
        ("LEGIT_KEY", "https://www.google.com/search?q=weather"),
        ("LEGIT_DEEP", "https://github.com/torvalds/linux"),
        ("LEGIT_DEEP", "https://www.github.com/torvalds/linux"),
        ("LEGIT_DEEP", "https://en.wikipedia.org/wiki/Phishing"),
        ("LEGIT_DEEP", "https://www.abc.net.au/news"),
        ("LEGIT_DEEP", "https://www.gov.uk/browse/benefits"),
        ("LEGIT_DEEP", "https://www.maptiler.com/on-prem-datasets/dataset/contours/europe/poland/podlaskie/"),
        ("PHISH_OBV", "http://secure-paypal-login.verify-account.tk/login?otp=9812"),
        ("PHISH_FN", "https://lamture.com/brauntrucking.com_invoicea293179_open_onedriveportal_document"),
        ("PHISH_FN", "https://phamarpillscentre.com/boxload/seleccione_medio_de_pago_codigo.php"),
        ("PHISH_FN", "https://precisesystems.com/wp-content/upgrade/usps-manage-informed-delivery"),
    ]
    probe_results = []
    for tag, u in probes:
        x = np.array([[uf.extract_url_features(u)[k] for k in feat_names]], dtype=np.float32)
        probe_results.append({
            "tag": tag,
            "url": u,
            "prob_A_baseline": float(models["A_baseline"].predict_proba(x)[0][1]),
            "prob_B1_plus_CC_raw": float(models["B1_plus_CC_raw"].predict_proba(x)[0][1]),
            "prob_B2_plus_CC_50_50": float(models["B2_plus_CC_50_50"].predict_proba(x)[0][1]),
        })

    # Save experimental B2 (class-balance-controlled) separately — NEVER overwrites production model!
    chosen_key = "B2_plus_CC_50_50"
    chosen_thr = variants_out[chosen_key]["calibration_pk_val"]["best_f1"]["threshold"]
    CANDIDATE_MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": models[chosen_key],
            "feature_names": feat_names,
            "all_feature_names": uf.ALL_FEATURE_NAMES,
            "advisory_only_features": uf.ADVISORY_ONLY_FEATURES,
            "extractor_version": uf.EXTRACTOR_VERSION,
            "threshold": float(chosen_thr),
            "threshold_status": "val_calibrated_experimental",
            "source": "real_public_dataset",
            "model_variant": "cc_tranco_ab_b2_50_50_experimental",
            "promoted_to_live_scanner": False,
        },
        CANDIDATE_MODEL_OUT,
        compress=JOBLIB_COMPRESS,
    )

    active_ref = json.loads(ACTIVE_BALANCED_METRICS.read_text(encoding="utf-8")) if ACTIVE_BALANCED_METRICS.exists() else None
    b1_t060 = variants_out["B1_plus_CC_raw"]["test_at_0_60"]
    b2_t060 = variants_out["B2_plus_CC_50_50"]["test_at_0_60"]
    a_t060 = variants_out["A_baseline"]["test_at_0_60"]

    target_90_met = any(
        (v["test_at_0_60"]["pk_overall"][k] >= 0.90 for k in ("accuracy", "precision", "recall", "f1_score"))
        and all(v["test_at_0_60"]["pk_overall"][k] >= 0.90 for k in ("accuracy", "precision", "recall", "f1_score"))
        for v in variants_out.values()
    )

    payload = {
        "module": "phishing_cc_tranco_ab_experiment",
        "experiment_id": "cc_tranco_ab_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "promoted_to_live_scanner": False,
        "active_production_model_modified": False,
        "target_90_plus_all_metrics_met": bool(target_90_met),
        "training_config": {
            "estimator": "RandomForestClassifier",
            "n_estimators": N_ESTIMATORS,
            "max_depth": MAX_DEPTH,
            "min_samples_leaf": MIN_SAMPLES_LEAF,
            "random_state": RANDOM_STATE,
            "outer_test_size": TEST_SIZE,
            "inner_val_size": VAL_SIZE,
            "joblib_compress": JOBLIB_COMPRESS,
            "sklearn_version": sklearn.__version__,
            "extractor_version": uf.EXTRACTOR_VERSION,
            "model_feature_count": len(feat_names),
            "model_feature_names": feat_names,
            "excluded_model_features": uf.ADVISORY_ONLY_FEATURES,
        },
        "dataset_provenance": {
            "phiusiil": {"file": "data/phishing/PhiUSIIL_Phishing_URL_Dataset.csv", "rows_raw": pk_cleaning.get("phiusiil_raw_rows")},
            "kaggle_malicious_urls": {"file": "data/phishing/malicious_phish.csv", "rows_raw": pk_cleaning.get("kaggle_raw_rows")},
            "commoncrawl_tranco": {
                "file": "data/phishing/cc_tranco_legit.csv",
                "manifest": "data/phishing/cc_tranco_manifest.json",
                "cc_crawl_id": cc_manifest.get("cc_crawl_id"),
                "tranco_list_id": cc_manifest.get("tranco_list_id"),
                "csv_sha256": cc_manifest.get("output_csv_sha256"),
                "label_role": "legitimate_only (label=0)",
            },
        },
        "cleaning": {
            "phiusiil_kaggle": {
                "final_clean_rows": pk_cleaning.get("final_clean_rows"),
                "canonical_conflicts_dropped": pk_cleaning.get("canonical_conflicts_dropped_count"),
                "canonical_dups_removed": pk_cleaning.get("canonical_dups_removed_within_and_across_datasets"),
            },
            "commoncrawl_tranco": cc_cleaning,
        },
        "splits": {
            "pk_outer_train_records": int(len(pk_outer_tr)),
            "pk_inner_train_records_before_undersampling": int(len(pk_in_tr)),
            "pk_inner_train_balanced_A_records": int(len(A_idx)),
            "pk_inner_val_records": int(len(pk_in_val)),
            "pk_outer_test_records_untouched": int(len(pk_outer_te)),
            "pk_outer_test_legitimate": int((y_pk_test == 0).sum()),
            "pk_outer_test_phishing": int((y_pk_test == 1).sum()),
            "cc_usable_rows": int(len(cc_usable)),
            "cc_inner_train_records": int(len(cc_in_tr)),
            "cc_inner_val_records": int(len(cc_in_val)),
            "cc_outer_test_records_untouched": int(len(cc_outer_te)),
            "domain_counts": {k: int(len(v)) for k, v in dom_sets.items()},
            "pairwise_domain_overlap_checks": overlap_checks,
            "undersampling_inner_train_only": undersamp_inner,
        },
        "active_production_reference": (
            {
                "model_path": active_ref.get("model_path"),
                "metrics_path": "results/multi_threat/phishing_real_balanced_metrics.json",
                "threshold": active_ref.get("threshold"),
                "test_metrics": active_ref.get("test_metrics"),
            }
            if active_ref
            else None
        ),
        "variants": variants_out,
        "summary_deltas_at_0_60": {
            "B1_minus_A_pk_fpr_pp": round((b1_t060["pk_overall"]["fpr"] - a_t060["pk_overall"]["fpr"]) * 100, 3),
            "B1_minus_A_pk_recall_pp": round((b1_t060["pk_overall"]["recall"] - a_t060["pk_overall"]["recall"]) * 100, 3),
            "B1_minus_A_pk_f1_pp": round((b1_t060["pk_overall"]["f1_score"] - a_t060["pk_overall"]["f1_score"]) * 100, 3),
            "B1_minus_A_cc_test_fpr_pp": round((b1_t060["cc_tranco_legit_test"]["overall_fpr"] - a_t060["cc_tranco_legit_test"]["overall_fpr"]) * 100, 3),
            "B2_minus_A_pk_fpr_pp": round((b2_t060["pk_overall"]["fpr"] - a_t060["pk_overall"]["fpr"]) * 100, 3),
            "B2_minus_A_pk_recall_pp": round((b2_t060["pk_overall"]["recall"] - a_t060["pk_overall"]["recall"]) * 100, 3),
            "B2_minus_A_pk_f1_pp": round((b2_t060["pk_overall"]["f1_score"] - a_t060["pk_overall"]["f1_score"]) * 100, 3),
            "B2_minus_A_cc_test_fpr_pp": round((b2_t060["cc_tranco_legit_test"]["overall_fpr"] - a_t060["cc_tranco_legit_test"]["overall_fpr"]) * 100, 3),
        },
        "probe_urls": probe_results,
        "experimental_candidate_model_path": str(CANDIDATE_MODEL_OUT.relative_to(ROOT).as_posix()),
        "experimental_candidate_model_size_bytes": int(CANDIDATE_MODEL_OUT.stat().st_size),
        "total_pipeline_seconds": round(time.perf_counter() - t_start, 3),
    }

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[6/6] Saved {METRICS_OUT} and {CANDIDATE_MODEL_OUT} ({CANDIDATE_MODEL_OUT.stat().st_size:,} B) in {payload['total_pipeline_seconds']}s", flush=True)
    return payload


if __name__ == "__main__":
    run_experiment()
