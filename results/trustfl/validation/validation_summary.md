# NSL-KDD Non-IID Validation Summary (Seeds 42, 43, 44)

Generated: `2026-12-31T14:21:53.209305+00:00`

- Shared settings: `nslkdd`, `non_iid`, 3 clients, 6 rounds, DP off, TLS on, `val_samples=15000`, `test.npz` (`n=22,544`).
- Statistics: **mean ± sample standard deviation (`ddof=1`, `n=3`)**.

## Clean (no attack, seeds 42/43/44)

| Method | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `fedavg` | 75.69% ± 0.49% | 91.99% ± 0.07% | 62.77% ± 0.91% | 74.62% ± 0.65% | 7.22% ± 0.07% |
| `trust_weight` | 75.76% ± 0.47% | 92.00% ± 0.06% | 62.88% ± 0.89% | 74.70% ± 0.63% | 7.22% ± 0.10% |
| `trust_isolate` | 75.76% ± 0.47% | 92.00% ± 0.06% | 62.88% ± 0.89% | 74.70% ± 0.63% | 7.22% ± 0.10% |

## label_flip on client_1, attack_start_round = 2 (seeds 42/43/44)

| Method | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `fedavg` | 24.26% ± 2.29% | 27.94% ± 3.98% | 21.19% ± 4.16% | 24.09% ± 4.17% | 71.69% ± 0.19% |
| `trust_weight` | 71.08% ± 0.17% | 91.45% ± 0.04% | 54.27% ± 0.30% | 68.11% ± 0.24% | 6.71% ± 0.02% |
| `trust_isolate` | 73.09% ± 0.25% | 91.70% ± 0.08% | 57.97% ± 0.43% | 71.03% ± 0.34% | 6.93% ± 0.02% |

## label_flip on client_1, attack_start_round = 1 (seeds 42/43/44)

| Method | Accuracy | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| `fedavg` | 58.80% ± 6.33% | 95.97% ± 1.64% | 28.91% ± 11.85% | 43.54% ± 13.45% | 1.70% ± 1.06% |
| `trust_weight` | 72.57% ± 0.53% | 91.66% ± 0.16% | 56.99% ± 0.91% | 70.28% ± 0.74% | 6.85% ± 0.05% |
| `trust_isolate` | 73.03% ± 0.09% | 91.75% ± 0.02% | 57.82% ± 0.17% | 70.94% ± 0.13% | 6.88% ± 0.02% |

## `client_1` Isolation Round (All 18 Attack Runs)

| Attack Start Round | Method | Seed | `client_1` Isolated | Alerts | Note |
|---:|---|---:|---|---:|---|
| 2 | `fedavg` | 42 | never | 0 | does not isolate by design |
| 2 | `fedavg` | 43 | never | 0 | does not isolate by design |
| 2 | `fedavg` | 44 | never | 0 | does not isolate by design |
| 2 | `trust_weight` | 42 | never | 5 | does not isolate by design |
| 2 | `trust_weight` | 43 | never | 5 | does not isolate by design |
| 2 | `trust_weight` | 44 | never | 5 | does not isolate by design |
| 2 | `trust_isolate` | 42 | Round 2 | 1 | isolated |
| 2 | `trust_isolate` | 43 | Round 2 | 1 | isolated |
| 2 | `trust_isolate` | 44 | Round 2 | 1 | isolated |
| 1 | `fedavg` | 42 | never | 0 | does not isolate by design |
| 1 | `fedavg` | 43 | never | 0 | does not isolate by design |
| 1 | `fedavg` | 44 | never | 0 | does not isolate by design |
| 1 | `trust_weight` | 42 | never | 6 | does not isolate by design |
| 1 | `trust_weight` | 43 | never | 6 | does not isolate by design |
| 1 | `trust_weight` | 44 | never | 6 | does not isolate by design |
| 1 | `trust_isolate` | 42 | Round 1 | 1 | isolated |
| 1 | `trust_isolate` | 43 | Round 1 | 1 | isolated |
| 1 | `trust_isolate` | 44 | Round 1 | 1 | isolated |

## Isolations of `client_0` or `client_2` (All 27 Runs)

None (`0` isolations of `client_0` or `client_2` across all 27 runs).

## Isolations of `client_1` in Clean Runs

None.
