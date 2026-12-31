"""Evaluate existing multi-class IDS checkpoints WITHOUT retraining or overwriting models.

Computes and verifies:
- accuracy, macro_precision, macro_recall, macro_f1, weighted_f1, macro_fpr
- per-class precision, recall, f1_score, fpr (one-vs-rest FP/(FP+TN)), support, tp, fp, fn, tn
- confusion_matrix (when the exact held-out test set is present on disk)

For CIC-IDS2017: if data/cicids2017/interim/cicids2017_sampled_v1.csv is absent,
this script does NOT fabricate a 6x6 confusion matrix; it algebraically derives the exact
one-vs-rest TP/FP/FN/TN/FPR counts from the saved per-class precision/recall/support and
verifies exact integer counts and total accuracy/record consistency.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch

from train_multiclass_ids import (
    MultiClassIDSNet,
    NSL_COLUMNS,
    NSL_MAP,
    OUT_MODELS,
    OUT_RESULTS,
    ROOT,
    _cic_family,
    compute_multiclass_metrics,
)


def _predict_checkpoint(key: str, X_test: np.ndarray) -> tuple[np.ndarray, list[str]]:
    ckpt = torch.load(OUT_MODELS / f"{key}_multiclass.pt", map_location="cpu", weights_only=True)
    model = MultiClassIDSNet(ckpt["input_features"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    preds: list[int] = []
    with torch.no_grad():
        for start in range(0, len(X_test), 4096):
            logits = model(torch.from_numpy(X_test[start : start + 4096]))
            preds.extend(logits.argmax(dim=1).numpy().tolist())
    return np.asarray(preds, dtype=np.int64), list(ckpt["class_names"])


def _verify_unchanged(key: str, old: dict, new: dict, tol: float = 1e-9) -> None:
    for field in ("accuracy", "macro_f1", "weighted_f1"):
        diff = abs(float(new[field]) - float(old[field]))
        if diff > tol:
            raise ValueError(
                f"[{key}] Metric mismatch on '{field}': existing={old[field]} vs evaluated={new[field]} (diff={diff})"
            )


def _evaluate_nslkdd(old: dict) -> dict:
    test_path = ROOT / "data" / "raw" / "KDDTest+.txt"
    test_df = pd.read_csv(test_path, header=None, names=NSL_COLUMNS)
    test_df["label"] = test_df["label"].astype(str).str.strip().str.lower()
    test_df["family"] = test_df["label"].map(lambda l: NSL_MAP.get(l, "DoS"))

    class_names = list(old["class_names"])
    c2i = {c: i for i, c in enumerate(class_names)}
    y_test = test_df["family"].map(c2i).to_numpy(dtype=np.int64)

    pre = joblib.load(OUT_MODELS / "nslkdd_multiclass_preprocessor.joblib")
    X_test = pre.transform(test_df.drop(columns=["label", "difficulty", "family"])).astype(np.float32)

    y_pred, ckpt_classes = _predict_checkpoint("nslkdd", X_test)
    assert ckpt_classes == class_names, "NSL-KDD class_names mismatch"

    computed = compute_multiclass_metrics(y_test, y_pred, class_names)
    _verify_unchanged("nslkdd", old, computed)
    updated = {
        **old,
        **computed,
        "metrics_source": "checkpoint_inference",
        "confusion_matrix_available": True,
    }
    return updated


def _evaluate_unsw(old: dict) -> dict:
    candidates = [
        ROOT / "data" / "unsw_nb15" / "UNSW_NB15_testing-set.csv",
        ROOT.parent / "data" / "unsw_nb15" / "raw" / "UNSW_NB15_testing-set.csv",
    ]
    test_path = next((p for p in candidates if p.exists()), None)
    if test_path is None:
        raise FileNotFoundError("UNSW_NB15_testing-set.csv not found")

    test_df = pd.read_csv(test_path)
    test_df["attack_cat"] = test_df["attack_cat"].fillna("Normal").astype(str).str.strip()

    class_names = list(old["class_names"])
    c2i = {c: i for i, c in enumerate(class_names)}
    y_test = test_df["attack_cat"].map(lambda c: c2i.get(c, 0)).to_numpy(dtype=np.int64)

    drop_cols = [c for c in ["id", "label", "attack_cat"] if c in test_df.columns]
    pre = joblib.load(OUT_MODELS / "unsw_nb15_multiclass_preprocessor.joblib")
    X_test = pre.transform(test_df.drop(columns=drop_cols)).astype(np.float32)

    y_pred, ckpt_classes = _predict_checkpoint("unsw_nb15", X_test)
    assert ckpt_classes == class_names, "UNSW-NB15 class_names mismatch"

    computed = compute_multiclass_metrics(y_test, y_pred, class_names)
    _verify_unchanged("unsw_nb15", old, computed)
    updated = {
        **old,
        **computed,
        "metrics_source": "checkpoint_inference",
        "confusion_matrix_available": True,
    }
    return updated


def _derive_exact_ovr_from_saved(old: dict, note: str) -> dict:
    """Derive exact one-vs-rest metrics from saved precision/recall/support when test CSV is missing."""
    total = int(old["test_records"])
    class_names = list(old["class_names"])
    per_class = {}
    prec_vals, rec_vals, fpr_vals = [], [], []
    tp_sum = 0
    fp_sum = 0

    for cls in class_names:
        pc = old["per_class"][cls]
        support = int(pc["support"])
        precision = float(pc["precision"])
        recall = float(pc["recall"])
        f1 = float(pc["f1_score"])

        tp_f = recall * support
        tp = int(round(tp_f))
        if abs(tp_f - tp) > 1e-6:
            raise ValueError(f"Non-integer TP derived for {cls}: {tp_f}")
        fn = support - tp

        if precision <= 0.0 or tp == 0:
            raise ValueError(f"Cannot uniquely recover FP for {cls} with precision={precision}, tp={tp}")
        fp_f = tp * (1.0 / precision - 1.0)
        fp = int(round(fp_f))
        if abs(fp_f - fp) > 1e-6:
            raise ValueError(f"Non-integer FP derived for {cls}: {fp_f}")
        tn = total - tp - fp - fn
        neg = fp + tn
        fpr = float(fp / neg) if neg > 0 else 0.0

        tp_sum += tp
        fp_sum += fp
        prec_vals.append(precision)
        rec_vals.append(recall)
        fpr_vals.append(fpr)
        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "fpr": fpr,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
        }

    if tp_sum + fp_sum != total:
        raise ValueError(f"Derived TP+FP={tp_sum + fp_sum} does not equal test_records={total}")
    derived_acc = tp_sum / total
    if abs(derived_acc - float(old["accuracy"])) > 1e-9:
        raise ValueError(f"Derived accuracy {derived_acc} != saved {old['accuracy']}")

    return {
        **old,
        "macro_precision": float(np.mean(prec_vals)) if prec_vals else 0.0,
        "macro_recall": float(np.mean(rec_vals)) if rec_vals else 0.0,
        "macro_fpr": float(np.mean(fpr_vals)) if fpr_vals else 0.0,
        "per_class": per_class,
        "confusion_matrix": None,
        "confusion_matrix_available": False,
        "metrics_source": "exact_from_saved_per_class_metrics",
        "confusion_matrix_note": note,
    }


def _evaluate_cic(old: dict) -> dict:
    csv_path = ROOT / "data" / "cicids2017" / "interim" / "cicids2017_sampled_v1.csv"
    if not csv_path.exists():
        return _derive_exact_ovr_from_saved(
            old,
            note=(
                "Original test source data/cicids2017/interim/cicids2017_sampled_v1.csv is absent; "
                "full 6x6 confusion_matrix is unavailable and left null. One-vs-rest TP/FP/FN/TN/FPR "
                "and macro_precision/macro_recall/macro_fpr are algebraically exact from saved "
                "per-class precision/recall/support (verified TP+FP=24,403 and TP/N=accuracy)."
            ),
        )

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df["family"] = df["Label"].map(_cic_family)
    sampled_parts = [grp.sample(n=min(len(grp), 30000), random_state=42) for _, grp in df.groupby("family")]
    df = pd.concat(sampled_parts, ignore_index=True)

    pre = joblib.load(OUT_MODELS / "cicids2017_multiclass_preprocessor.joblib")
    feature_cols = pre["feature_cols"]
    X_df = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    X_df = X_df.fillna(X_df.median(numeric_only=True)).fillna(0.0).clip(lower=-1e9, upper=1e9)

    class_names = list(old["class_names"])
    c2i = {c: i for i, c in enumerate(class_names)}
    y_all = df["family"].map(c2i).to_numpy(dtype=np.int64)
    _, X_test_raw, _, y_test = train_test_split(X_df, y_all, test_size=0.2, random_state=42, stratify=y_all)
    X_test = pre["scaler"].transform(X_test_raw).astype(np.float32)

    y_pred, ckpt_classes = _predict_checkpoint("cicids2017", X_test)
    assert ckpt_classes == class_names, "CIC-IDS2017 class_names mismatch"

    computed = compute_multiclass_metrics(y_test, y_pred, class_names)
    _verify_unchanged("cicids2017", old, computed)
    return {
        **old,
        **computed,
        "metrics_source": "checkpoint_inference",
        "confusion_matrix_available": True,
    }


def main() -> None:
    summary_path = OUT_RESULTS / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    updated_summary = {}
    for key, fn in (
        ("nslkdd", _evaluate_nslkdd),
        ("unsw_nb15", _evaluate_unsw),
        ("cicids2017", _evaluate_cic),
    ):
        updated = fn(summary[key])
        updated_summary[key] = updated
        (OUT_RESULTS / f"{key}_multiclass_metrics.json").write_text(
            json.dumps(updated, indent=2), encoding="utf-8"
        )
        print(
            f"[{updated['dataset_display']}] source={updated['metrics_source']} "
            f"acc={updated['accuracy']:.4f} macro_f1={updated['macro_f1']:.4f} "
            f"macro_prec={updated['macro_precision']:.4f} macro_recall={updated['macro_recall']:.4f} "
            f"macro_fpr={updated['macro_fpr']:.4f} cm={'yes' if updated['confusion_matrix_available'] else 'no'}"
        )

    summary_path.write_text(json.dumps(updated_summary, indent=2), encoding="utf-8")
    print(f"Updated summary saved to {summary_path}")


if __name__ == "__main__":
    main()
