# NSL-KDD Non-IID Attack Sweep Summary (`noise_poison` & `scaling_attack`)

Generated: `2026-12-31T14:32:58.524700+00:00`

- Shared settings: `nslkdd`, `non_iid`, 3 clients, 6 rounds, DP off, TLS on, `val_samples=15000`, `attack_start_round=2`, malicious client = `client_1`, `test.npz` (`n=22,544`).
- Statistics: **mean ± sample standard deviation (`ddof=1`, `n=3`: seeds 42, 43, 44)**.

## Clean (no attack, reused, seeds 42/43/44)

| Method | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `fedavg` | 75.69% ± 0.49% | 91.99% ± 0.07% | 62.77% ± 0.91% | 74.62% ± 0.65% | 7.22% ± 0.07% |
| `trust_weight` | 75.76% ± 0.47% | 92.00% ± 0.06% | 62.88% ± 0.89% | 74.70% ± 0.63% | 7.22% ± 0.10% |
| `trust_isolate` | 75.76% ± 0.47% | 92.00% ± 0.06% | 62.88% ± 0.89% | 74.70% ± 0.63% | 7.22% ± 0.10% |

## noise_poison (std=1.5) on client_1, attack_start_round = 2 (seeds 42/43/44)

| Method | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `fedavg` | 42.30% ± 7.33% | 49.80% ± 8.26% | 40.60% ± 4.06% | 44.57% ± 4.83% | 55.46% ± 15.88% |
| `trust_weight` | 43.38% ± 10.83% | 51.72% ± 12.79% | 42.43% ± 5.17% | 46.28% ± 7.05% | 55.37% ± 23.00% |
| `trust_isolate` | 73.09% ± 0.25% | 91.70% ± 0.08% | 57.97% ± 0.43% | 71.03% ± 0.34% | 6.93% ± 0.02% |

## scaling_attack (scale=-5.0) on client_1, attack_start_round = 2 (seeds 42/43/44)

| Method | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `fedavg` | 43.08% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% |
| `trust_weight` | 43.08% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% | 0.00% ± 0.00% |
| `trust_isolate` | 72.44% ± 0.13% | 91.59% ± 0.22% | 56.79% ± 0.36% | 70.11% ± 0.23% | 6.89% ± 0.24% |

## `client_1` Isolation Round (18 Attack Runs)

| Attack | Method | Seed | `client_1` Isolated | Alerts | Reason / Note |
|---|---|---:|---|---:|---|
| `noise_poison_c1_start_round_2` | `fedavg` | 42 | never | 0 | does not isolate by design |
| `noise_poison_c1_start_round_2` | `fedavg` | 43 | never | 0 | does not isolate by design |
| `noise_poison_c1_start_round_2` | `fedavg` | 44 | never | 0 | does not isolate by design |
| `noise_poison_c1_start_round_2` | `trust_weight` | 42 | never | 3 | does not isolate by design |
| `noise_poison_c1_start_round_2` | `trust_weight` | 43 | never | 3 | does not isolate by design |
| `noise_poison_c1_start_round_2` | `trust_weight` | 44 | never | 3 | does not isolate by design |
| `noise_poison_c1_start_round_2` | `trust_isolate` | 42 | Round 2 | 1 | peer_gap(0.820>=0.18); norm_spike(148.40>10.18); direction_anomaly(cos=0.07) |
| `noise_poison_c1_start_round_2` | `trust_isolate` | 43 | Round 2 | 1 | peer_gap(0.825>=0.18); norm_spike(148.37>9.80); direction_anomaly(cos=0.06) |
| `noise_poison_c1_start_round_2` | `trust_isolate` | 44 | Round 2 | 1 | peer_gap(0.826>=0.18); norm_spike(148.39>10.26); direction_anomaly(cos=0.07) |
| `scaling_attack_c1_start_round_2` | `fedavg` | 42 | never | 0 | does not isolate by design |
| `scaling_attack_c1_start_round_2` | `fedavg` | 43 | never | 0 | does not isolate by design |
| `scaling_attack_c1_start_round_2` | `fedavg` | 44 | never | 0 | does not isolate by design |
| `scaling_attack_c1_start_round_2` | `trust_weight` | 42 | never | 4 | does not isolate by design |
| `scaling_attack_c1_start_round_2` | `trust_weight` | 43 | never | 7 | does not isolate by design |
| `scaling_attack_c1_start_round_2` | `trust_weight` | 44 | never | 5 | does not isolate by design |
| `scaling_attack_c1_start_round_2` | `trust_isolate` | 42 | Round 3 | 1 | peer_gap(0.320>=0.18); norm_spike(26.56>16.82); direction_anomaly(cos=0.21) |
| `scaling_attack_c1_start_round_2` | `trust_isolate` | 43 | Round 3 | 1 | low_trust(0.157<0.55); norm_spike(26.68>17.71); direction_anomaly(cos=0.21) |
| `scaling_attack_c1_start_round_2` | `trust_isolate` | 44 | Round 3 | 1 | peer_gap(0.337>=0.18); norm_spike(26.26>15.83); direction_anomaly(cos=0.22) |

## False Isolations (Honest Clients Across All 27 Runs)

None (`0` false isolations across all 27 runs).

## Missed Attackers (`trust_isolate`)

None (`trust_isolate` isolated `client_1` in 6/6 attack runs).