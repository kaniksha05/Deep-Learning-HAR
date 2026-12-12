# Human Activity Recognition with Neural Networks (Deep Learning Project 3)

A systematic investigation of **Dense Neural Networks (MLPs)** versus **classical machine learning models** on the **UCI Human Activity Recognition (HAR) Using Smartphones** dataset (Reyes-Ortiz et al., 2013), with strict participant-grouped evaluation, pipeline sanity checks, error analysis, and a deployment/monitoring proposal.

---

## Repository Structure

```text
Human-Activity-Recognition/
├── data/
│   ├── raw/UCI HAR Dataset/        # Official UCI HAR dataset (10,299 samples, 561 features)
│   └── processed/                  # Deterministic participant-grouped splits, scaler, metadata
├── notebooks/
│   ├── 01_data_exploration.ipynb   # Task 1: EDA, redundancy/PCA, leakage-free participant splits
│   ├── 02_baseline_models.ipynb    # Task 2: Dummy, LogReg, LinearSVC, RBF SVC, Random Forest
│   ├── 03_sanity_checks.ipynb      # Task 3: Initial loss, grad flow, small-batch overfit, shuffled-label check
│   ├── 04_neural_network.ipynb     # Task 4: 7 controlled Dense NN experiments + 3-seed stability
│   ├── 05_evaluation.ipynb         # Task 5: Official test set evaluation & compute-cost comparison
│   ├── 06_generalization.ipynb     # Task 6: Per-participant generalization & random vs. grouped CV
│   └── 07_error_analysis.ipynb     # Task 7: Confusions, bursts, confidence, feature-group importance
├── models/                         # Saved classical baselines (.joblib) & best Dense NN (.pt + config)
├── results/                        # All JSON metrics, test predictions, and figures (.png)
├── README.md
├── requirements.txt
└── Final_Report.pdf                # Complete report covering Tasks 1–8 and Final Reflection
```

---

## Key Results Summary (Official Test Set — 9 Unseen Participants, n = 2,947)

| Model | Val Macro-F1 (4 Subj) | **Test Acc (9 Subj)** | **Test Macro-F1** | Train Time | Inference (ms / 1k) | Size on Disk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LinearSVC (`C=0.1`)** | 0.9693 | **0.9593** | **0.9599** | 1.47 s | 0.37 ms | 27.1 KB |
| **Dense NN (`256-128-64, BN+GELU`)** | **0.9849** | 0.9532 | 0.9532 | 4.30 s | 0.47 ms | 738.9 KB |
| **RBF SVC (`C=5.0`)** | 0.9376 | 0.9508 | 0.9496 | 0.43 s | 241.49 ms | 7,788.7 KB |
| **Logistic Regression (`C=0.1`)** | 0.9463 | 0.9481 | 0.9480 | 0.07 s | 0.09 ms | 14.1 KB |
| **Random Forest (`depth=12`)** | 0.9051 | 0.9257 | 0.9222 | 0.95 s | 4.64 ms | 8,435.1 KB |
| **Dummy (Most Frequent)** | 0.0498 | 0.1822 | 0.0514 | 0.004 s | 0.003 ms | 0.6 KB |

### Headline Takeaways
* **Pipeline verified before tuning:** Initial loss matched theoretical $-\ln(1/6) = 1.7918$ (`1.7957 ± 0.0076`), gradients flowed cleanly across all layers, small-batch memorization hit **100% accuracy / 0.000001 loss** on 36 samples, and a shuffled-label control stayed at chance (**16.77% val acc**).
* **Was Deep Learning justified?** On these 561 pre-engineered features, **no clear predictive advantage** emerged on the official test set: `LinearSVC (C=0.1)` edged out our best regularized Dense NN (`0.9599` vs. `0.9532` Macro-F1) at **27× smaller disk size**. However, the Dense NN outperformed `LinearSVC` on static postures (`SITTING`, `STANDING`, and `LAYING` at 100% recall) and natively provides calibrated softmax probabilities.
* **Unseen-user variance matters:** Per-participant test Macro-F1 ranged from **0.8745 to 0.9951** across the 9 unseen volunteers. Naive random 5-fold CV inflated Macro-F1 by **+5.10%** (`0.9873` vs. `0.9364`) and underestimated fold standard deviation by **12×** due to overlapping sliding windows.
* **Physical root cause of errors:** `SITTING ↔ STANDING` accounts for **55.8%** of Dense NN errors and **64.2%** of `LinearSVC` errors (86 errors shared by both models). Grouped permutation importance confirmed **`tGravityAcc`** (`-0.326` Macro-F1 drop) as the dominant signal family.

---

## Reproducing the Results

1. **Create a virtual environment and install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Dataset:** The official UCI HAR dataset is expected in `data/raw/UCI HAR Dataset/`. (Source: [UCI ML Repository, doi:10.24432/C54S4K](https://doi.org/10.24432/C54S4K).)
3. **Run notebooks sequentially (`01` → `07`):**
   ```bash
   jupyter notebook notebooks/
   ```
   Notebook `01_data_exploration.ipynb` generates deterministic participant-grouped splits in `data/processed/` (`seed=42`) that are reused across Notebooks `02`–`07`.

---

## Full Report
See [`Final_Report.pdf`](Final_Report.pdf) for the complete written analysis covering Tasks 1–8 (including the Deployment, Drift & Monitoring proposal) and Final Reflection.
