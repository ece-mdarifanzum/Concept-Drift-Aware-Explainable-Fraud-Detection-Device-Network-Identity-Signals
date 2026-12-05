# MSc Thesis & IEEE Paper Proposal

**Working Title:**  
*Concept-Drift-Aware and Explainable Digital Payment Fraud Detection Using Device-Network Identity Signals*

**Degree Program:** MSc in Electronics and Telecommunication Engineering (ETE)  
**Research Area:** Cybersecurity, Network/Device Telemetry, FinTech Payment Systems, Explainable Machine Learning  
**Target Publication Format:** IEEE Conference (Double-Column, Maximum 6 Pages, IEEE Xplore Track: Computer Network and Security / AI and Data Analytics)

---

## 1. Motivation & Engineering Relevance (Why MSc in ETE)
Digital payment platforms and Mobile Financial Services (MFS) rely heavily on **device, session, and network communication layers** (IP metadata, proxy/VPN indicators, device fingerprints, OS/browser/client signatures, and temporal network activity) to authenticate transactions in real time.

However, two practical cybersecurity challenges arise in production FinTech networks:
1. **Adversarial & Temporal Concept Drift:** Fraudsters continuously rotate devices, proxies, and attack vectors over time. Models evaluated via random train/test splits suffer from temporal data leakage and overestimate production accuracy.
2. **Opaque Models & Latency Constraints:** Black-box deep/ensemble models lack actionable explanations for Security Operations Center (SOC) analysts and risk engineers, while heavy architectures may violate real-time payment gateway latency budgets.

This thesis explicitly centers **Device-Network Identity Signals** alongside transaction context under **chronological concept-drift evaluation** and **real-time inference latency benchmarking**, directly aligning **Telecommunication/Network Telemetry (ETE)** with **FinTech Cybersecurity**.

---

## 2. Research Questions & Testable Hypotheses
- **RQ1 (Device-Network Signal Value):** How much predictive and early-warning gain do device- and network-identity features provide over transaction-only features under chronological evaluation?
  - *H1:* Integrating engineered device-network identity aggregation and anomaly features significantly improves PR-AUC and MCC over transaction-only baselines across later time windows.
- **RQ2 (Concept-Drift Robustness):** How severely do static ML/DL models degrade under temporal drift, and does drift-aware adaptation (sliding-window retraining / drift-triggered updating / sample time-decay weighting) mitigate degradation?
  - *H2:* Drift-aware periodic/triggered adaptation maintains higher MCC and lower false-negative rate across future time slices than a static model trained only on the initial period.
- **RQ3 (Explainability & Latency Trade-off):** Can SHAP-based feature attribution reveal shifting attack-vector signatures (e.g., proxy/device spoofing drift) while keeping per-transaction inference latency within real-time payment gateway thresholds?

---

## 3. Benchmark Dataset & Leakage-Free Protocol
- **Primary Benchmark Dataset:** **IEEE-CIS Fraud Detection** (released by the IEEE Computational Intelligence Society and Vesta Corporation; ~590,000 real-world e-commerce/card-not-present transactions with ~3.5% fraud rate, containing both a **Transaction table** and an **Identity table** with device, network, IP/domain, and digital-signature attributes).
- **Strict Anti-Leakage Rules:**
  1. **Chronological Split Only:** Partition strictly by transaction timestamp (`TransactionDT`) into ordered Train / Validation / Future Test windows (zero random shuffling across time).
  2. **Fit-on-Train Only:** All missing-value imputers, target/frequency encoders, scalers, and class-imbalance handlers are fit strictly inside each training window.
  3. **No Test-Set Model Selection:** Hyperparameters and decision thresholds are chosen on validation windows only.
  4. **Data Ethics:** No proprietary or customer PII from any employer is used.

---

## 4. Proposed Methodology & Baselines
1. **Feature Taxonomy:** Separate features into (a) *Transaction Core*, (b) *Device-Network Identity Signals* (device type/info, network/domain/proxy indicators, identity missingness patterns, entity velocity/co-occurrence), and (c) *Combined Cross-Layer Signals*.
2. **Baseline Models:** Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, and an MLP/TabNet or temporal neural baseline.
3. **Concept-Drift Strategies:**
   - Static baseline (train once, evaluate across sequential future windows)
   - Expanding-window retraining
   - Sliding-window / exponential time-decay weighting
   - Drift-triggered update (e.g., monitoring PSI / ADWIN / validation MCC drop)
4. **Evaluation Metrics:**
   - Imbalance-aware metrics: **PR-AUC**, **Matthews Correlation Coefficient (MCC)**, **F1**, **Precision**, **Recall@Fixed-FPR** (critical for FinTech alert budgets), and **ROC-AUC**
   - Systems metrics: **Inference Latency (ms/sample)** and **Model Memory Footprint (MB)**
5. **Statistical & Explainability Analysis:**
   - Multi-seed runs (5 seeds) reporting Mean ± Std
   - **Wilcoxon signed-rank test** and **Friedman test** across time windows/baselines
   - **SHAP** summary & temporal feature-importance drift plots

---

## 5. Planned 6-Page IEEE Paper Structure
- **I. Introduction:** FinTech device-network threat landscape, concept drift problem, 3–4 clear contributions.
- **II. Related Work:** Digital payment fraud detection, device/network identity telemetry, concept-drift adaptation, and XAI gaps (with comparison table).
- **III. Proposed Framework:** Feature groups, drift-aware adaptation pipeline, threat model, and latency considerations.
- **IV. Experimental Setup:** Chronological IEEE-CIS partitioning, baselines, leakage controls, metrics.
- **V. Results & Discussion:** Window-by-window drift curves, ablation (Transaction-only vs. Device-Network vs. Combined), statistical tests, SHAP drift analysis, latency comparison, limitations.
- **VI. Conclusion:** Key findings and deployment guidance for FinTech/telecom security teams.
