# Literature Synthesis & Research Gap (10 Core Papers)

All 10 open-access reference PDFs are stored in `papers/references/` and indexed in `notes/literature_matrix.csv` and `paper/refs.bib`.

## Thematic Grouping

### 1. Concept Drift & Streaming Fraud Detection
- **Lu et al. (2018/2020, IEEE TKDE)** [`01_Lu_2020_Learning_under_Concept_Drift_Review.pdf`]: Establishes the standard 3-stage framework (drift detection, drift understanding, drift adaptation).
- **Lucas et al. (2019, IEEE AIKE)** [`03_Lucas_2019_Dataset_Shift_Credit_Card_Fraud.pdf`]: Quantifies day-by-day dataset shift in card transactions into drift-aware features.
- **Lucas & Jurgovsky (2020, Survey)** [`04_Lucas_2020_Credit_Card_Fraud_ML_Survey.pdf`]: Highlights severe class imbalance, dataset shift, and sequential modeling challenges in payment fraud.
- **Yelleti (2025, ROSFD)** [`05_Yelleti_2025_ROSFD_Online_Streaming_Fraud_Concept_Drift.pdf`]: Combines offline warm-start with ADWIN/DDM/EDDM triggered updates to reduce unnecessary retraining.

### 2. Device-Network Identity & Graph Signals on IEEE-CIS
- **Hari et al. (2026, RGH-GNN)** [`07_Hari_2026_RGH_GNN_Financial_Fraud_Detection.pdf`]: Models shared accounts and devices on IEEE-CIS using a LightGBM risk-gated heterogeneous GNN (`AUC-ROC = 0.914`).

### 3. Explainable AI (SHAP), Calibration & Drift Stability
- **Lundberg & Lee (2017, NeurIPS)** [`02_Lundberg_2017_SHAP_Interpreting_Model_Predictions.pdf`]: Introduces SHAP additive feature attributions.
- **Ozechi (2026)** [`06_Ozechi_2026_Does_Explainability_Survive_Data_Drift.pdf`]: Evaluates whether local explanations remain faithful under covariate shift on IEEE-CIS, concluding that explanation fidelity requires continuous monitoring alongside accuracy.
- **Swaqeeb (2026, BIBM Dhaka)** [`08_Swaqeeb_2026_Bangladesh_Digital_Banking_Explainable_Fraud.pdf`]: Benchmarks chronological evaluation, Platt calibration, and SHAP on PaySim (`PR-AUC = 0.5658`, `ROC-AUC = 0.9068`) for Bangladesh's digital banking context, explicitly noting PaySim's synthetic nature and lack of real-world device/network signals.
- **Ogunsusi et al. (2026, WJARR)** [`09_Ogunsusi_2026_Trusted_Financial_Data_IEEE_CIS_SHAP.pdf`]: Applies adaptive multi-agent orchestration + SHAP on IEEE-CIS (`Recall = 0.9366`, `ROC-AUC = 0.9474`).
- **Ramirez et al. (2026)** [`10_Ramirez_2026_Cost_Dependent_Decision_Thresholds_Fraud.pdf`]: Demonstrates chronological validation and Bayes Minimum Risk thresholding on IEEE-CIS (reducing estimated cost by `50.16%` vs. 0.5 cutoff).

## Identified Research Gap for This MSc (ETE) Thesis
Prior work on IEEE-CIS and digital payment fraud addresses **heterogeneous device graphs** (Hari et al., 2026), **cost thresholding** (Ramirez et al., 2026), **explanation decay under shift** (Ozechi, 2026), or **synthetic mobile-money pipelines** (Swaqeeb, 2026) in isolation. None provides a **unified, leakage-free chronological study** that simultaneously:
1. Isolates **Device-Network Identity Signals** vs. core transaction attributes via strict cross-layer ablations;
2. Quantifies **temporal concept-drift degradation** and compares static vs. drift-adaptive policies using **MCC, PR-AUC, and Recall@Fixed-FPR**;
3. Tracks **SHAP attribution drift** across time windows alongside **per-transaction inference latency (ms)** for real-time FinTech/telecom deployment.
