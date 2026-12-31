"""Run 18 NSL-KDD non-IID validation experiments:
{fedavg, trust_weight, trust_isolate} x {noise_poison, scaling_attack}
for seeds 42, 43, 44 with attacker=client_1 and attack_start_round=2.

Saves under new folders in results/trustfl/validation/ and models/trustfl/validation/.
Never overwrites existing outputs and does not modify src/, thresholds, or attack strength.
"""

from pathlib import Path
import subprocess
import sys

ROOT = Path(r"c:\Users\admin\Desktop\trustfl-ids")
PYTHON = str(ROOT / ".venv" / "Scripts" / "python.exe")
RUNNER = str(ROOT / "src" / "run_trustfl_experiment.py")

DEFENSES = ("fedavg", "trust_weight", "trust_isolate")
ATTACKS = ("noise_poison", "scaling_attack")
SEEDS = (42, 43, 44)

jobs = []
for attack in ATTACKS:
    for seed in SEEDS:
        folder = f"{attack}_seed_{seed}"
        res_dir = ROOT / "results" / "trustfl" / "validation" / folder
        mod_dir = ROOT / "models" / "trustfl" / "validation" / folder
        for defense in DEFENSES:
            exp = f"nslkdd_noniid_{defense}_{attack}_c1_s{seed}"
            jobs.append((exp, defense, attack, seed, res_dir, mod_dir))

print(f"Total jobs queued: {len(jobs)}", flush=True)
for idx, (exp, defense, attack, seed, res_dir, mod_dir) in enumerate(jobs, start=1):
    out_json = res_dir / f"{exp}.json"
    out_pt = mod_dir / f"{exp}.pt"
    if out_json.exists() or out_pt.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {out_json} or {out_pt}")

    port = 8200 + idx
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
        "--poison-client", "1",
        "--attack-start-round", "2",
        "--seed", str(seed),
        "--results-dir", str(res_dir),
        "--models-dir", str(mod_dir),
    ]
    print(f"\n[{idx:02d}/{len(jobs)}] START {exp} (attack={attack}, seed={seed}, port={port})", flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        if line.startswith(("[Round", "DONE ", "Starting ", "=== ")):
            print("  " + line, flush=True)
    if proc.returncode != 0:
        print(f"FAILED {exp} (exit={proc.returncode})", flush=True)
        print(proc.stdout[-2000:], flush=True)
        print(proc.stderr[-2000:], flush=True)
        sys.exit(proc.returncode)

print("\nALL 18 ATTACK SWEEP RUNS COMPLETED SUCCESSFULLY.", flush=True)
