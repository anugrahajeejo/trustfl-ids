"""Source-balanced, regularized phishing URL Random Forest training pipeline.

Reuses the shared URL feature extractor (`src/multi_threat/url_features.py`) and the
dataset loading/cleaning/splitting utilities (`src/multi_threat/train_phishing_real.py`)
so preprocessing, label mapping, canonical deduplication, and the domain-grouped outer
test split match the earlier candidate pipeline exactly.

Key differences from `train_phishing_real.py`:
  - Applies deterministic 4-group source+class undersampling ONLY to the outer training
    partition (Kaggle benign, Kaggle phishing, PhiUSIIL legitimate, PhiUSIIL phishing).
  - Leaves the outer held-out test set completely untouched during training and evaluation.
  - Trains a regularized RandomForestClassifier (n_estimators=150, max_depth=20,
    min_samples_leaf=5, random_state=42, n_jobs=-1) saved with joblib compress=3.
  - Stores provisional threshold=0.60 (carried forward from the earlier separate
    calibration-split experiment; NOT tuned on the untouched outer test set).

Outputs (does NOT overwrite the live synthetic baseline or earlier candidate):
  - models/multi_threat/phishing_rf_real_balanced.joblib
  - results/multi_threat/phishing_real_balanced_metrics.json
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupShuffleSplit

try:
    from .train_phishing_real import (
        KAGGLE_CSV,
        PHIUSIIL_CSV,
        RANDOM_STATE,
        ROOT,
        TEST_SIZE,
        _binary_metrics,
        load_and_clean_datasets,
    )
    from .url_features import (
        ADVISORY_ONLY_FEATURES,
        ALL_FEATURE_NAMES,
        EXTRACTOR_VERSION,
        MODEL_FEATURE_NAMES,
        extract_url_features,
    )
except ImportError:
    from train_phishing_real import (
        KAGGLE_CSV,
        PHIUSIIL_CSV,
        RANDOM_STATE,
        ROOT,
        TEST_SIZE,
        _binary_metrics,
        load_and_clean_datasets,
    )
    from url_features import (
        ADVISORY_ONLY_FEATURES,
        ALL_FEATURE_NAMES,
        EXTRACTOR_VERSION,
        MODEL_FEATURE_NAMES,
        extract_url_features,
    )

MODEL_OUT = ROOT / "models" / "multi_threat" / "phishing_rf_real_balanced.joblib"
METRICS_OUT = ROOT / "results" / "multi_threat" / "phishing_real_balanced_metrics.json"

N_ESTIMATORS = 150
MAX_DEPTH = 20
MIN_SAMPLES_LEAF = 5
JOBLIB_COMPRESS = 3

PROVISIONAL_THRESHOLD = 0.60
THRESHOLD_STATUS = "provisional"
MODEL_SOURCE = "real_public_dataset"
MODEL_VARIANT = "source_balanced_regularized_rf"

SOURCE_CLASS_GROUPS = [
    ("kaggle_malicious_urls", 0, "kaggle_benign"),
    ("kaggle_malicious_urls", 1, "kaggle_phishing"),
    ("phiusiil", 0, "phiusiil_legitimate"),
    ("phiusiil", 1, "phiusiil_phishing"),
]


def _undersample_train_groups(
    source_arr: np.ndarray,
    y_train: np.ndarray,
    seed: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict]:
    """Deterministically undersample the 4 (source, class) groups in the train split only."""
    group_indices: dict[str, np.ndarray] = {}
    before_counts: dict[str, int] = {}

    for src_name, label_val, group_label in SOURCE_CLASS_GROUPS:
        idx = np.flatnonzero((source_arr == src_name) & (y_train == label_val))
        if len(idx) == 0:
            raise ValueError(f"Training partition has zero rows for group '{group_label}'")
        group_indices[group_label] = idx
        before_counts[group_label] = int(len(idx))

    target_per_group = min(before_counts.values())
    rng = np.random.default_rng(seed)

    selected_parts = []
    after_counts: dict[str, int] = {}
    for _, _, group_label in SOURCE_CLASS_GROUPS:
        idx = group_indices[group_label]
        chosen = rng.choice(idx, size=target_per_group, replace=False)
        selected_parts.append(chosen)
        after_counts[group_label] = int(len(chosen))

    selected_idx = np.sort(np.concatenate(selected_parts))
    report = {
        "strategy": "deterministic_random_undersampling_4_source_class_groups",
        "applied_to": "outer_training_partition_only",
        "test_set_modified": False,
        "random_state": seed,
        "target_per_group": int(target_per_group),
        "counts_before": before_counts,
        "counts_after": after_counts,
        "total_before": int(len(y_train)),
        "total_after": int(len(selected_idx)),
    }
    return selected_idx, report


def _evaluate_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sources: np.ndarray,
    threshold: float,
) -> tuple[dict, dict[str, dict]]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    overall = _binary_metrics(y_true, y_pred, y_prob)
    per_source = {}
    for src_name in sorted(np.unique(sources).tolist()):
        mask = sources == src_name
        per_source[src_name] = _binary_metrics(y_true[mask], y_pred[mask], y_prob[mask])
    return overall, per_source


def train_balanced() -> dict:
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()

    # 1. Load, map labels, clean conflicts, canonical deduplicate (exact pipeline reuse)
    df, cleaning_report = load_and_clean_datasets()
    y = df["label"].to_numpy(dtype=np.int64)
    groups = df["domain"].to_numpy()
    sources = df["source_dataset"].to_numpy()

    # 2. Extract shared 20 features; select 19 model features (exclude advisory-only has_https)
    extracted = [extract_url_features(u) for u in df["url"].tolist()]
    X = np.array([[row[k] for k in MODEL_FEATURE_NAMES] for row in extracted], dtype=np.float32)

    # 3. Domain-grouped outer train/test split (exact match to train_phishing_real.py)
    splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    train_domains = set(groups[train_idx].tolist())
    test_domains = set(groups[test_idx].tolist())
    domain_overlap = train_domains & test_domains
    assert len(domain_overlap) == 0, f"Domain leakage detected: {len(domain_overlap)} overlapping domains"

    # Outer held-out test set remains completely untouched
    X_test, y_test, test_sources = X[test_idx], y[test_idx], sources[test_idx]

    # 4. Source-and-class-balanced undersampling on outer training partition ONLY
    train_sources_full = sources[train_idx]
    y_train_full = y[train_idx]
    bal_local_idx, undersampling_report = _undersample_train_groups(
        train_sources_full, y_train_full, seed=RANDOM_STATE
    )
    bal_train_idx = train_idx[bal_local_idx]
    X_train_bal, y_train_bal = X[bal_train_idx], y[bal_train_idx]
    bal_sources = sources[bal_train_idx]

    # 5. Train regularized Random Forest
    fit_start = time.perf_counter()
    clf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    clf.fit(X_train_bal, y_train_bal)
    fit_duration = time.perf_counter() - fit_start

    # 6. Single untouched outer-test evaluation at provisional threshold (no tuning on test)
    y_prob = clf.predict_proba(X_test)[:, 1]
    overall_060, per_source_060 = _evaluate_at_threshold(
        y_test, y_prob, test_sources, PROVISIONAL_THRESHOLD
    )
    # Reference metrics at 0.50 recorded solely for comparison (not used for selection)
    overall_050, per_source_050 = _evaluate_at_threshold(
        y_test, y_prob, test_sources, 0.50
    )

    total_nodes = int(sum(est.tree_.node_count for est in clf.estimators_))
    max_observed_depth = int(max(est.tree_.max_depth for est in clf.estimators_))
    avg_observed_depth = float(np.mean([est.tree_.max_depth for est in clf.estimators_]))

    split_report = {
        "strategy": "GroupShuffleSplit",
        "group_key": "registrable_domain",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "outer_train_records_before_undersampling": int(len(train_idx)),
        "balanced_train_records": int(len(bal_train_idx)),
        "test_records": int(len(test_idx)),
        "test_set_untouched": True,
        "unique_domains_total": int(df["domain"].nunique()),
        "unique_domains_outer_train": int(len(train_domains)),
        "unique_domains_balanced_train": int(len(set(groups[bal_train_idx].tolist()))),
        "unique_domains_test": int(len(test_domains)),
        "overlapping_domains_count": int(len(domain_overlap)),
    }

    class_distribution = {
        "overall": {"legitimate_0": int((y == 0).sum()), "phishing_1": int((y == 1).sum())},
        "outer_train_before_undersampling": {
            "legitimate_0": int((y_train_full == 0).sum()),
            "phishing_1": int((y_train_full == 1).sum()),
        },
        "balanced_train": {
            "legitimate_0": int((y_train_bal == 0).sum()),
            "phishing_1": int((y_train_bal == 1).sum()),
        },
        "test": {"legitimate_0": int((y_test == 0).sum()), "phishing_1": int((y_test == 1).sum())},
    }

    def _source_counts(arr: np.ndarray) -> dict[str, int]:
        vals, cnts = np.unique(arr, return_counts=True)
        return {str(v): int(c) for v, c in zip(vals, cnts)}

    dataset_contribution = {
        "overall": _source_counts(sources),
        "outer_train_before_undersampling": _source_counts(train_sources_full),
        "balanced_train": _source_counts(bal_sources),
        "test": _source_counts(test_sources),
    }

    training_config = {
        "estimator": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "max_depth": MAX_DEPTH,
        "min_samples_leaf": MIN_SAMPLES_LEAF,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "joblib_compress": JOBLIB_COMPRESS,
        "threshold": PROVISIONAL_THRESHOLD,
        "threshold_status": THRESHOLD_STATUS,
        "extractor_version": EXTRACTOR_VERSION,
        "sklearn_version": sklearn.__version__,
        "fit_duration_seconds": round(fit_duration, 3),
        "total_tree_nodes": total_nodes,
        "max_observed_depth": max_observed_depth,
        "avg_observed_depth": round(avg_observed_depth, 3),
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
        for name, imp in sorted(
            zip(MODEL_FEATURE_NAMES, clf.feature_importances_),
            key=lambda kv: kv[1],
            reverse=True,
        )
    }

    # 7. Save compressed model bundle
    bundle = {
        "model": clf,
        "feature_names": MODEL_FEATURE_NAMES,
        "all_feature_names": ALL_FEATURE_NAMES,
        "advisory_only_features": ADVISORY_ONLY_FEATURES,
        "extractor_version": EXTRACTOR_VERSION,
        "threshold": PROVISIONAL_THRESHOLD,
        "threshold_status": THRESHOLD_STATUS,
        "source": MODEL_SOURCE,
        "model_variant": MODEL_VARIANT,
        "dataset_provenance": provenance,
        "training_config": training_config,
        "split_report": split_report,
        "undersampling_report": undersampling_report,
    }
    joblib.dump(bundle, MODEL_OUT, compress=JOBLIB_COMPRESS)
    model_size_bytes = int(MODEL_OUT.stat().st_size)
    total_duration = time.perf_counter() - t_start

    # 8. Save metrics document (top-level keys compatible with dashboards + full provenance)
    metrics_doc = {
        "module": "phishing_detection",
        "source": MODEL_SOURCE,
        "model_variant": MODEL_VARIANT,
        "extractor_version": EXTRACTOR_VERSION,
        "threshold": PROVISIONAL_THRESHOLD,
        "threshold_status": THRESHOLD_STATUS,
        "note": (
            "Source-balanced, regularized Random Forest trained on combined PhiUSIIL + Kaggle "
            "(benign/phishing only) raw URLs with `has_https` excluded from model input and "
            "domain-grouped outer splitting. Four-group undersampling applied to outer training "
            "partition only; outer test set remained untouched. Threshold 0.60 is provisional "
            "(carried forward from prior calibration-split analysis, not tuned on this test set). "
            "Not yet integrated into the live scanner."
        ),
        "train_records": int(len(bal_train_idx)),
        "outer_train_records_before_undersampling": int(len(train_idx)),
        "test_records": int(len(test_idx)),
        "accuracy": overall_060["accuracy"],
        "precision": overall_060["precision"],
        "recall": overall_060["recall"],
        "f1_score": overall_060["f1_score"],
        "fpr": overall_060["fpr"],
        "roc_auc": overall_060["roc_auc"],
        "confusion_matrix": overall_060["confusion_matrix"],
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
        "undersampling_report": undersampling_report,
        "class_distribution": class_distribution,
        "dataset_contribution": dataset_contribution,
        "test_metrics": overall_060,
        "per_source_test_metrics": per_source_060,
        "reference_threshold_0_50": {
            "threshold": 0.50,
            "note": "Reference comparison only; not used to tune or select the provisional threshold.",
            "test_metrics": overall_050,
            "per_source_test_metrics": per_source_050,
        },
        "feature_importances": feature_importances,
        "model_path": str(MODEL_OUT.relative_to(ROOT).as_posix()),
        "model_file_size_bytes": model_size_bytes,
        "total_pipeline_seconds": round(total_duration, 3),
    }
    METRICS_OUT.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")

    print(
        f"[Phishing Balanced] bal_train={len(bal_train_idx):,} "
        f"(from {len(train_idx):,}) test={len(test_idx):,} "
        f"overlap_domains={len(domain_overlap)} "
        f"size={model_size_bytes / (1024 * 1024):.2f} MB "
        f"fit={fit_duration:.2f}s total={total_duration:.2f}s"
    )
    print(
        f"[t={PROVISIONAL_THRESHOLD:.2f} provisional] "
        f"acc={overall_060['accuracy']:.4f} prec={overall_060['precision']:.4f} "
        f"rec={overall_060['recall']:.4f} f1={overall_060['f1_score']:.4f} "
        f"fpr={overall_060['fpr']:.4f} roc_auc={overall_060['roc_auc']:.4f}"
    )
    print(
        f"[t=0.50 reference]   "
        f"acc={overall_050['accuracy']:.4f} prec={overall_050['precision']:.4f} "
        f"rec={overall_050['recall']:.4f} f1={overall_050['f1_score']:.4f} "
        f"fpr={overall_050['fpr']:.4f} roc_auc={overall_050['roc_auc']:.4f}"
    )
    print(f"Saved model to {MODEL_OUT}")
    print(f"Saved metrics to {METRICS_OUT}")
    return metrics_doc


if __name__ == "__main__":
    train_balanced()
