# Experiment Log

Record every experiment chronologically. Never tune hyperparameters on the test set and never omit negative or inconclusive runs.

| Exp ID | Date | Experiment / Model | Split Strategy | Seeds | Key Config | Val / Future Test PR-AUC | Future Test MCC / ROC-AUC | Latency (ms/tx) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| EXP-001 | 2026-12-05 | Synthetic Drift Smoke Benchmark (`results/smoke/`) | Chronological (6 windows, 3,000 synthetic rows) | 2 seeds (`42, 101`) | `random_forest`, `lightgbm`, 3 modes x 3 strategies | RF Sliding Combined: `0.0978` | MCC `0.0309`, ROC-AUC `0.6244` | `0.0248–0.2708` | Pipeline verification only (synthetic fixture) |
| EXP-002 | 2026-12-05 | Full IEEE-CIS Benchmark (`results/ieee_cis/`, Kaggle Run `nayonengineer/ieee-cis-concept-drift-device-network-fraud`) | Chronological (6 windows, 590,540 rows, 3.50% fraud) | 5 seeds (`42, 101, 202, 303, 404`) | `lightgbm`, `xgboost`, `random_forest`, `logistic_regression`; 3 modes x 3 strategies; PSI threshold `0.10`; target FPR `0.02` | **LGBM Sliding Combined:** `0.4904 ± 0.0130` (vs Static `0.4770 ± 0.0060`, Wilcoxon `p=0.0051`) | **LGBM Sliding Combined:** MCC `0.4484 ± 0.0078`, ROC-AUC `0.8841` (W5 ROC-AUC `0.8986` vs Static `0.8589`) | LGBM `0.0068`, XGB `0.0028`, RF `0.0064`, LR `0.0034` | `drift_triggered` (`PSI>=0.10`) stayed `PSI<=0.0096` (0 extra retrains); `combined` vs `tx_only` `p=0.1876` (LGBM), `p=0.00056` (LR); `dn_card_velocity_24h` SHAP doubled `0.0628 -> 0.1171` |
