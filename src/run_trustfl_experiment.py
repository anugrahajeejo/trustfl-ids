"""Orchestrator to run a local 3-client TrustFL-IDS experiment (with TLS, DP, attacks, isolation)."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
PYTHON = sys.executable


def run_experiment(
    dataset: str,
    partition: str,
    defense: str,
    experiment: str,
    rounds: int = 8,
    port: int = 8085,
    dp: bool = False,
    tls: bool = False,
    poison_client: int | None = None,
    attack: str = "none",
    attack_start_round: int = 2,
    max_samples: int | None = None,
    noise_multiplier: float = 0.8,
    seed: int = 42,
    results_dir: str | None = None,
    models_dir: str | None = None,
):
    addr = f"127.0.0.1:{port}"
    server_cmd = [
        PYTHON,
        str(SRC / "trustfl_server.py"),
        "--dataset", dataset,
        "--partition", partition,
        "--defense", defense,
        "--experiment", experiment,
        "--rounds", str(rounds),
        "--server-address", addr,
        "--seed", str(seed),
    ]
    if results_dir:
        server_cmd.extend(["--results-dir", str(Path(results_dir).resolve())])
    if models_dir:
        server_cmd.extend(["--models-dir", str(Path(models_dir).resolve())])
    if dp:
        server_cmd.append("--dp")
    if tls:
        server_cmd.append("--tls")

    print(f"\n=== Launching {experiment} ({addr}) ===", flush=True)
    server = subprocess.Popen(server_cmd, cwd=str(SRC))
    time.sleep(2.5)

    clients = []
    try:
        for cid in range(3):
            c_attack = attack if (poison_client is not None and cid == poison_client) else "none"
            cmd = [
                PYTHON,
                str(SRC / "trustfl_client.py"),
                "--dataset", dataset,
                "--client-id", str(cid),
                "--partition", partition,
                "--server-address", addr,
                "--attack", c_attack,
                "--attack-start-round", str(attack_start_round),
                "--noise-multiplier", str(noise_multiplier),
                "--seed", str(seed),
            ]
            if dp:
                cmd.append("--dp")
            if tls:
                cmd.append("--tls")
            if max_samples is not None:
                cmd.extend(["--max-samples", str(max_samples)])
            clients.append(subprocess.Popen(cmd, cwd=str(SRC)))

        server_rc = server.wait(timeout=600)
        for p in clients:
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
        if server_rc != 0:
            raise RuntimeError(f"Server exited with code {server_rc}")
    finally:
        for p in [server, *clients]:
            if p.poll() is None:
                p.kill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["nslkdd", "cicids2017", "unsw_nb15"], required=True)
    parser.add_argument("--partition", choices=["iid", "non_iid"], default="iid")
    parser.add_argument("--defense", choices=["fedavg", "trust_weight", "trust_isolate"], default="trust_isolate")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--port", type=int, default=8085)
    parser.add_argument("--dp", action="store_true")
    parser.add_argument("--tls", action="store_true")
    parser.add_argument("--poison-client", type=int, choices=[0, 1, 2], default=None)
    parser.add_argument("--attack", choices=["none", "label_flip", "noise_poison", "scaling_attack"], default="none")
    parser.add_argument("--attack-start-round", type=int, default=2)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--noise-multiplier", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", default=None)
    parser.add_argument("--models-dir", default=None)
    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        partition=args.partition,
        defense=args.defense,
        experiment=args.experiment,
        rounds=args.rounds,
        port=args.port,
        dp=args.dp,
        tls=args.tls,
        poison_client=args.poison_client,
        attack=args.attack,
        attack_start_round=args.attack_start_round,
        max_samples=args.max_samples,
        noise_multiplier=args.noise_multiplier,
        seed=args.seed,
        results_dir=args.results_dir,
        models_dir=args.models_dir,
    )


if __name__ == "__main__":
    main()
