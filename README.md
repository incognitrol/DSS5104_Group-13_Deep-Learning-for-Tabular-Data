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
├── master_results_ledger.csv  # Aggregated metrics across all experiments
└── README.md                  # Project documentation