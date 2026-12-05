# Concept-Drift-Aware & Explainable Fraud Detection with Device-Network Identity Signals

**MSc in Electronics and Telecommunication Engineering (ETE) Thesis & IEEE Conference Paper Repository**  
Focus: **Cybersecurity for Digital Payments / FinTech** using **Device-Network Identity Telemetry, Temporal Concept-Drift Adaptation, and Explainable AI (XAI)**.

---

## Repository Structure

```text
.
├── configs/                  # Experiment & split configuration
├── data/                     # Local datasets (git-ignored; never commit PII/raw data)
├── docs/
│   └── THESIS_PROPOSAL.md    # MSc ETE Thesis & IEEE Paper Proposal for supervisor review
├── experiments/
│   └── experiment_log.md     # Reproducible experiment tracking table
├── notes/
│   └── literature_matrix.csv # Literature review comparison matrix
├── paper/
│   ├── main.tex              # IEEEtran 6-page double-column conference template
│   └── refs.bib              # Verified BibTeX references
├── src/                      # Modular, leakage-free Python pipeline
├── tests/                    # Unit tests for temporal splits & metrics
└── requirements.txt
```

## Core Research Pillars
1. **ETE / Network-Layer Focus:** Emphasizes device fingerprinting, network/proxy/IP identity attributes, session telemetry, and inference latency (ms/transaction) under real-time FinTech gateway constraints.
2. **Concept-Drift Awareness:** Evaluates models strictly in chronological order (no random shuffling leakage) to measure robustness as attacker patterns evolve over time.
3. **Explainability & Statistical Rigor:** Uses SHAP attributions across time windows, multi-seed evaluation, MCC / PR-AUC / F1 metrics, and non-parametric significance testing (Wilcoxon / Friedman).
4. **Reproducibility:** Uses public benchmark datasets (e.g., IEEE-CIS Fraud Detection; never unapproved proprietary employer/customer data).

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q

# Quick end-to-end synthetic drift smoke test (generates results/*.csv and results/*.png)
python -m src.run_experiments --synthetic-smoke --output-dir results/smoke

# Full IEEE-CIS experiment (after placing train_transaction.csv & train_identity.csv in data/raw/)
python -m src.run_experiments --data-dir data/raw --output-dir results/ieee_cis

# Or run on Kaggle cloud (30 GB RAM, pre-mounted IEEE-CIS dataset):
# Upload/import kaggle/ieee_cis_concept_drift.ipynb on Kaggle (with ieee-fraud-detection + Internet ON),
# or push via CLI once ~/.kaggle/kaggle.json is configured:
# kaggle kernels push -p kaggle/
```
