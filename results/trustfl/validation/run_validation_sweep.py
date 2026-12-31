from pathlib import Path
import subprocess
import sys

ROOT = Path(r"c:\Users\admin\Desktop\trustfl-ids")
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
RUNNER = str(ROOT / "src" / "run_trustfl_experiment.py")

DEFENSES = ("fedavg", "trust_weight", "trust_isolate")

jobs = []

# 1. Repeat the same 6 runs (attack_start_round=2) with seeds 43 and 44
for seed in (43, 44):
    res_dir = ROOT / "results" / "trustfl" / "validation" / f"seed_{seed}_start_r2"
    mod_dir = ROOT / "models" / "trustfl" / "validation" / f"seed_{seed}_start_r2"
    for defense in DEFENSES:
        jobs.append((f"nslkdd_noniid_{defense}_clean_s{seed}", defense, "none", None, 2, seed, res_dir, mod_dir))
    for defense in DEFENSES:
        jobs.append((f"nslkdd_noniid_{defense}_labelflip_c1_s{seed}", defense, "label_flip", 1, 2, seed, res_dir, mod_dir))

# 2. 3 label_flip cases for seeds 42, 43, 44 with attack_start_round=1
for seed in (42, 43, 44):
    res_dir = ROOT / "results" / "trustfl" / "validation" / f"start_r1_seed_{seed}"
    mod_dir = ROOT / "models" / "trustfl" / "validation" / f"start_r1_seed_{seed}"
    for defense in DEFENSES:
        jobs.append((f"nslkdd_noniid_{defense}_labelflip_c1_r1_s{seed}", defense, "label_flip", 1, 1, seed, res_dir, mod_dir))

print(f"Total jobs queued: {len(jobs)}", flush=True)

for idx, (exp, defense, attack, poison_client, start_r, seed, res_dir, mod_dir) in enumerate(jobs, start=1):
    out_json = res_dir / f"{exp}.json"
    out_pt = mod_dir / f"{exp}.pt"
    if out_json.exists() or out_pt.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_json} or {out_pt}")

    port = 8100 + idx
    cmd = [
        PYTHON,
        RUNNER,
        "--dataset", "nslkdd",
        "--partition", "non_iid",
        "--defense", defense,
        "--experiment", exp,
        "--rounds", "6",
        "--port", str(port),
        "--tls",
        "--attack", attack,
        "--attack-start-round", str(start_r),
        "--seed", str(seed),
        "--results-dir", str(res_dir),
        "--models-dir", str(mod_dir),
    ]
    if poison_client is not None:
        cmd.extend(["--poison-client", str(poison_client)])

    print(f"\n[{idx:02d}/{len(jobs)}] START {exp} (seed={seed}, start_r={start_r}, port={port})", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    # Print only summary lines so logs stay concise
    for line in proc.stdout.splitlines():
        if line.startswith(("[Round", "DONE ", "Starting ", "=== ")):
            print("  " + line, flush=True)
    if proc.returncode != 0:
        print(f"FAILED {exp} (exit={proc.returncode})", flush=True)
        print(proc.stdout[-2000:], flush=True)
        print(proc.stderr[-2000:], flush=True)
        sys.exit(proc.returncode)

print("\nALL 21 VALIDATION SWEEP RUNS COMPLETED SUCCESSFULLY.", flush=True)
