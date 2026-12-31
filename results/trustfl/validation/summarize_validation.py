"""Generate summary statistics from the 27 saved NSL-KDD non-IID validation JSONs.

Does not retrain, rerun, or modify any existing experiment output or src/ file.
Computes sample mean and sample standard deviation (ddof=1) over seeds 42, 43, and 44.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np

VAL_DIR = Path(__file__).resolve().parent
OUT_JSON = VAL_DIR / "validation_summary.json"
OUT_MD = VAL_DIR / "validation_summary.md"

METRICS = ("accuracy", "precision", "recall", "f1_score", "fpr")

GROUPS = {
    "clean_no_attack": {
        "label": "Clean (no attack, seeds 42/43/44)",
        "is_attack": False,
        "attack_start_round": None,
        "methods": {
            "fedavg": [
                (42, "nslkdd_noniid_fedavg_clean.json"),
                (43, "seed_43_start_r2/nslkdd_noniid_fedavg_clean_s43.json"),
                (44, "seed_44_start_r2/nslkdd_noniid_fedavg_clean_s44.json"),
            ],
            "trust_weight": [
                (42, "nslkdd_noniid_trust_weight_clean.json"),
                (43, "seed_43_start_r2/nslkdd_noniid_trust_weight_clean_s43.json"),
                (44, "seed_44_start_r2/nslkdd_noniid_trust_weight_clean_s44.json"),
            ],
            "trust_isolate": [
                (42, "nslkdd_noniid_trust_isolate_clean.json"),
                (43, "seed_43_start_r2/nslkdd_noniid_trust_isolate_clean_s43.json"),
                (44, "seed_44_start_r2/nslkdd_noniid_trust_isolate_clean_s44.json"),
            ],
        },
    },
    "label_flip_c1_start_round_2": {
        "label": "label_flip on client_1, attack_start_round = 2 (seeds 42/43/44)",
        "is_attack": True,
        "attack_start_round": 2,
        "methods": {
            "fedavg": [
                (42, "nslkdd_noniid_fedavg_labelflip_c1.json"),
                (43, "seed_43_start_r2/nslkdd_noniid_fedavg_labelflip_c1_s43.json"),
                (44, "seed_44_start_r2/nslkdd_noniid_fedavg_labelflip_c1_s44.json"),
            ],
            "trust_weight": [
                (42, "nslkdd_noniid_trust_weight_labelflip_c1.json"),
                (43, "seed_43_start_r2/nslkdd_noniid_trust_weight_labelflip_c1_s43.json"),
                (44, "seed_44_start_r2/nslkdd_noniid_trust_weight_labelflip_c1_s44.json"),
            ],
            "trust_isolate": [
                (42, "nslkdd_noniid_trust_isolate_labelflip_c1.json"),
                (43, "seed_43_start_r2/nslkdd_noniid_trust_isolate_labelflip_c1_s43.json"),
                (44, "seed_44_start_r2/nslkdd_noniid_trust_isolate_labelflip_c1_s44.json"),
            ],
        },
    },
    "label_flip_c1_start_round_1": {
        "label": "label_flip on client_1, attack_start_round = 1 (seeds 42/43/44)",
        "is_attack": True,
        "attack_start_round": 1,
        "methods": {
            "fedavg": [
                (42, "start_r1_seed_42/nslkdd_noniid_fedavg_labelflip_c1_r1_s42.json"),
                (43, "start_r1_seed_43/nslkdd_noniid_fedavg_labelflip_c1_r1_s43.json"),
                (44, "start_r1_seed_44/nslkdd_noniid_fedavg_labelflip_c1_r1_s44.json"),
            ],
            "trust_weight": [
                (42, "start_r1_seed_42/nslkdd_noniid_trust_weight_labelflip_c1_r1_s42.json"),
                (43, "start_r1_seed_43/nslkdd_noniid_trust_weight_labelflip_c1_r1_s43.json"),
                (44, "start_r1_seed_44/nslkdd_noniid_trust_weight_labelflip_c1_r1_s44.json"),
            ],
            "trust_isolate": [
                (42, "start_r1_seed_42/nslkdd_noniid_trust_isolate_labelflip_c1_r1_s42.json"),
                (43, "start_r1_seed_43/nslkdd_noniid_trust_isolate_labelflip_c1_r1_s43.json"),
                (44, "start_r1_seed_44/nslkdd_noniid_trust_isolate_labelflip_c1_r1_s44.json"),
            ],
        },
    },
}


def extract_run(path: Path) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    summary = doc["summary"]
    tm = summary["test_metrics"]
    cm = tm["confusion_matrix"]
    tn, fp = int(cm[0][0]), int(cm[0][1])
    fn, tp = int(cm[1][0]), int(cm[1][1])
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None

    first_iso_round: dict[int, int] = {}
    first_iso_reason: dict[int, str] = {}
    for rnd in doc["rounds"]:
        rnum = int(rnd["round"])
        for c in rnd["clients"]:
            cid = int(c["client_id"])
            if c.get("isolated") and cid not in first_iso_round:
                first_iso_round[cid] = rnum
                first_iso_reason[cid] = str(c.get("isolation_reason") or "")

    return {
        "experiment": summary["experiment"],
        "rounds": len(doc["rounds"]),
        "test_records": int(summary["test_records"]),
        "accuracy": float(tm["accuracy"]),
        "precision": float(tm["precision"]),
        "recall": float(tm["recall"]),
        "f1_score": float(tm["f1_score"]),
        "fpr": fpr,
        "confusion_matrix": cm,
        "quarantined_clients": [int(x) for x in summary["quarantined_clients"]],
        "num_alerts": int(summary["num_alerts"]),
        "first_isolated_round": first_iso_round,
        "first_isolated_reason": first_iso_reason,
    }


def pct_stat(stat: dict) -> str:
    return f"{stat['mean']*100:.2f}% ± {stat['sample_std']*100:.2f}%"


def main() -> None:
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "nslkdd",
        "partition": "non_iid",
        "num_clients": 3,
        "rounds": 6,
        "dp_enabled": False,
        "tls_enabled": True,
        "seeds": [42, 43, 44],
        "std_definition": "sample standard deviation (ddof=1)",
        "total_runs": 0,
        "conditions": {},
        "client_1_isolation_per_attack_run": [],
        "client_0_or_2_isolations": [],
        "clean_run_client_1_isolations": [],
    }

    md_lines = [
        "# NSL-KDD Non-IID Validation Summary (Seeds 42, 43, 44)",
        "",
        f"Generated: `{report['generated_at']}`",
        "",
        "- Shared settings: `nslkdd`, `non_iid`, 3 clients, 6 rounds, DP off, TLS on, `val_samples=15000`, `test.npz` (`n=22,544`).",
        "- Statistics: **mean ± sample standard deviation (`ddof=1`, `n=3`)**.",
        "",
    ]

    for cond_key, cond_cfg in GROUPS.items():
        cond_out = {
            "label": cond_cfg["label"],
            "is_attack": cond_cfg["is_attack"],
            "attack_start_round": cond_cfg["attack_start_round"],
            "methods": {},
        }
        md_lines.extend([
            f"## {cond_cfg['label']}",
            "",
            "| Method | Accuracy | Precision | Recall | F1 | FPR |",
            "|---|---:|---:|---:|---:|---:|",
        ])

        for method, entries in cond_cfg["methods"].items():
            runs_out = []
            for seed, rel_path in entries:
                path = VAL_DIR / rel_path
                info = extract_run(path)
                info["seed"] = seed
                info["file"] = rel_path
                runs_out.append(info)
                report["total_runs"] += 1

                for cid in (0, 2):
                    if cid in info["first_isolated_round"]:
                        report["client_0_or_2_isolations"].append({
                            "condition": cond_key,
                            "method": method,
                            "seed": seed,
                            "file": rel_path,
                            "client_id": cid,
                            "round": info["first_isolated_round"][cid],
                            "reason": info["first_isolated_reason"][cid],
                        })

                if not cond_cfg["is_attack"] and 1 in info["first_isolated_round"]:
                    report["clean_run_client_1_isolations"].append({
                        "condition": cond_key,
                        "method": method,
                        "seed": seed,
                        "file": rel_path,
                        "client_id": 1,
                        "round": info["first_isolated_round"][1],
                        "reason": info["first_isolated_reason"][1],
                    })

                if cond_cfg["is_attack"]:
                    iso_round = info["first_isolated_round"].get(1)
                    note = (
                        "does not isolate by design"
                        if method in ("fedavg", "trust_weight")
                        else ("isolated" if iso_round is not None else "missed")
                    )
                    report["client_1_isolation_per_attack_run"].append({
                        "condition": cond_key,
                        "attack_start_round": cond_cfg["attack_start_round"],
                        "method": method,
                        "seed": seed,
                        "file": rel_path,
                        "client_1_isolated_round": f"Round {iso_round}" if iso_round is not None else "never",
                        "reason": info["first_isolated_reason"].get(1),
                        "num_alerts": info["num_alerts"],
                        "note": note,
                    })

            stats = {}
            for mkey in METRICS:
                arr = np.array([r[mkey] for r in runs_out], dtype=np.float64)
                stats[mkey] = {
                    "mean": float(arr.mean()),
                    "sample_std": float(arr.std(ddof=1)),
                    "per_seed": {str(r["seed"]): float(r[mkey]) for r in runs_out},
                }

            cond_out["methods"][method] = {"stats": stats, "runs": runs_out}
            md_lines.append(
                f"| `{method}` | {pct_stat(stats['accuracy'])} | {pct_stat(stats['precision'])} | "
                f"{pct_stat(stats['recall'])} | {pct_stat(stats['f1_score'])} | {pct_stat(stats['fpr'])} |"
            )

        report["conditions"][cond_key] = cond_out
        md_lines.append("")

    md_lines.extend([
        "## `client_1` Isolation Round (All 18 Attack Runs)",
        "",
        "| Attack Start Round | Method | Seed | `client_1` Isolated | Alerts | Note |",
        "|---:|---|---:|---|---:|---|",
    ])
    for row in report["client_1_isolation_per_attack_run"]:
        md_lines.append(
            f"| {row['attack_start_round']} | `{row['method']}` | {row['seed']} | "
            f"{row['client_1_isolated_round']} | {row['num_alerts']} | {row['note']} |"
        )

    md_lines.extend([
        "",
        "## Isolations of `client_0` or `client_2` (All 27 Runs)",
        "",
    ])
    if report["client_0_or_2_isolations"]:
        for item in report["client_0_or_2_isolations"]:
            md_lines.append(
                f"- `{item['file']}` (`{item['method']}`, seed {item['seed']}): "
                f"`client_{item['client_id']}` at Round {item['round']} ({item['reason']})"
            )
    else:
        md_lines.append("None (`0` isolations of `client_0` or `client_2` across all 27 runs).")

    md_lines.extend([
        "",
        "## Isolations of `client_1` in Clean Runs",
        "",
        "None." if not report["clean_run_client_1_isolations"] else json.dumps(report["clean_run_client_1_isolations"], indent=2),
        "",
    ])

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUT_MD.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {OUT_JSON} and {OUT_MD} ({report['total_runs']} runs summarized).")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
