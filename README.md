# DSS5104_Group-13_Deep-Learning-for-Tabular-Data
This is the GitHub repository for Group 13 in DSS5104, for the Deep Learning for Tabular Data assignment

## Project Overview
This repository contains a comprehensive empirical benchmark comparing classical machine learning algorithms against modern deep learning architectures on tabular data. The project investigates whether neural networks can outperform or match the efficiency of tree-based ensembles across various tabular structures.

**Models Evaluated:**
* **Classical Baselines:** Linear/Ridge Regression, XGBoost
* **Deep Learning:** TabNet (Attention-based), Tabular ResNet (MLP-based)

**Datasets Utilized:**
1.  **California Housing:** Continuous numerical regression.
2.  **Adult Income:** Mixed categorical/numerical classification.
3.  **Porto Seguro:** Highly imbalanced classification (Safe Driver Prediction).

## Repository Structure
```text
├── data/
│   └── processed/             # Generated preprocessed features (Train/Val/Test)
├── 01_data_preprocessing.ipynb
├── 02_baseline_models.ipynb
├── 03_deep_learning_models_v2.ipynb
├── 04_evaluation_and_viz.ipynb
├── ps_train.csv.zip           # Compressed Porto Seguro training data
├── adult.data.csv             # Adult Income dataset
├── adult.test                 # Adult Income dataset
├── master_results_ledger.csv  # Aggregated metrics across all experiments
├── README.md                  # Project documentation
└── requirements.txt           # Required dependencies 
```

## Setup & Installation
All code is developed in Python using Jupyter Notebooks. To reproduce these experiments:

1. Clone the repository.
2. Install the required dependencies using the `requirements.txt` file by inputting `pip install -r requirements.txt`
3. Run the notebooks sequentially from `01` to `04`.

**Note on the Porto Seguro Dataset:** Due to GitHub's file size constraints, the raw `ps_train.csv` (115MB) has been compressed into `ps_train.csv.zip` (26MB). Notebook 01 utilizes Pandas' native decompression capabilities (`pd.read_csv('ps_train.csv.zip')`) to read the file directly into memory without requiring manual extraction.

## Evaluation Methodology
* **Data Splitting:** A standardized 60/20/20 (Train/Validation/Test) split was applied. For imbalanced datasets (Porto Seguro), stratified sampling was strictly enforced.
* **Hyperparameter Tuning:** `Optuna` was utilized to optimize model parameters.
* **Sensitivity Testing:** To ensure robustness, final model evaluations report the mean and standard deviation across at least 3 random seed initializations, utilizing stochastic solvers for linear models.

## Key Findings
1. **Performance:** XGBoost consistently dominated classical tabular datasets, natively handling irregular decision boundaries. Deep learning architectures like TabNet closed the gap on datasets with complex categorical relationships (e.g., Adult Income) through learned embeddings.
2. **The Accuracy Paradox:** On the highly imbalanced Porto Seguro dataset, all models defaulted to predicting the majority class, achieving a static accuracy of ~0.963. Model discriminative power was instead differentiated via ROC-AUC scores.
3. **Feature Importance Divergence:** Tree-based models (XGBoost) exhibited a vulnerability to high-cardinality continuous noise, heavily weighting non-predictive statistical metrics (like `fnlwgt`). TabNet's sparse sequential attention successfully ignored this noise, distributing importance across valid semantic features.
4. **Inference Cost:** XGBoost executed predictions in fractions of a millisecond. Deep learning architectures exhibited inference latencies up to two orders of magnitude slower, making them less practical for high-throughput API deployment.
5. **Final Verdict:** For standard tabular data, XGBoost remains the definitive recommendation due to its superior accuracy-to-compute ratio and minimal preprocessing overhead. Deep tabular models are best reserved for multi-modal architectures or self-supervised pre-training scenarios.
