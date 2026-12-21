# Spaceship Titanic — Binary Classification Pipeline

**Author:** Hrayr Hovsepyan

## Overview

End-to-end supervised machine learning classification pipeline predicting whether passengers aboard the *Spaceship Titanic* were transported to an alternate dimension (`Transported`) during a spacetime anomaly. The workflow covers domain-driven missing-value imputation (using `CryoSleep`, passenger group IDs, and cabin/planet rules), feature engineering, one-hot encoding, 5-fold stratified cross-validation across five classification families, hyperparameter tuning via `GridSearchCV`, out-of-fold ensemble evaluation, error analysis, and Kaggle leaderboard submission.

---

## Project Structure

```text
SPACESHIP-TITANIC-HRAYR-HOVSEPYAN/
├── data/
│   ├── raw/                                  # Untouched Kaggle files (train.csv, test.csv, sample_submission.csv)
│   └── processed/                            # Cleaned, engineered, and encoded datasets (train_processed.csv, test_processed.csv)
├── notebooks/
│   ├── 01_EDA.ipynb                          # Exploratory analysis, domain-aware imputation, feature engineering, encoding
│   └── 02_Models.ipynb                       # 5-fold Stratified CV, FULL vs. REDUCED A/B test, GridSearchCV tuning, error analysis
├── results/
│   ├── figures/                              # Saved EDA, model comparison, confusion matrix, and feature importance plots (.png)
│   └── submissions/
│       └── model_comparison_spaceship.csv    # 5-fold Stratified CV accuracy leaderboard across all evaluated models
├── submissions/
│   ├── submission_spaceship.csv              # Final Kaggle test predictions (4,277 rows: PassengerId, Transported)
│   └── kaggle_score.png                      # Screenshot of Kaggle public leaderboard submission score
└── README.md
```

---

## How to Run the Notebooks

1. **Install dependencies:**

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```
2. **Run EDA & Feature Engineering (`notebooks/01_EDA.ipynb`):**
   * Loads `data/raw/train.csv` and `data/raw/test.csv`.
   * Applies domain-aware missing-value imputation (zeroing luxury amenity spending for `CryoSleep == True` passengers, inferring shared `HomePlanet` and cabin attributes within passenger groups, and fitting training-only medians/modes to prevent data leakage).
   * Engineers group, cabin (`Deck`, `CabinNum`, `Side`), and spending aggregation features (`TotalSpend`, `HasSpend`, log-transformed spend), one-hot encodes categorical columns, and exports `data/processed/train_processed.csv` and `data/processed/test_processed.csv`.
3. **Run Modeling & Submission (`notebooks/02_Models.ipynb`):**
   * Evaluates models using **5-fold Stratified Cross-Validation (`StratifiedKFold`, `random_state=42`)** scored by exact **classification accuracy**.
   * Runs an A/B feature-set comparison (`FULL` vs. `REDUCED`), tunes all five model families with `GridSearchCV`, evaluates a soft-voting probability ensemble, generates permutation feature importance and out-of-fold error diagnostics in `results/figures/`, and exports `submissions/submission_spaceship.csv`.

---

## Results & Winning Model

| Rank | Model | Feature Set | 5-Fold Stratified CV Accuracy |
| :--- | :--- | :--- | :---: |
| **1** | **HistGradientBoosting (Tuned) — Winner** | **FULL** | **0.81710 (81.71%)** |
| 2 | Soft-Vote Ensemble (70% HGB + 10% GB + 20% RF) | FULL+REDUCED | 0.81468 (81.47%) |
| 3 | Gradient Boosting (Tuned) | FULL | 0.81192 (81.19%) |
| 4 | Random Forest (Tuned) | REDUCED | 0.80536 (80.54%) |
| 5 | Logistic Regression (Tuned) | FULL | 0.79903 (79.90%) |
| 6 | KNN (Tuned) | REDUCED | 0.79282 (79.28%) |
| 7 | Baseline (`DummyClassifier` Most Frequent) | FULL | 0.50362 (50.36%) |

* **Winning Model:** Tuned **`HistGradientBoostingClassifier`** trained on the `FULL` engineered feature set, achieving a **5-fold Stratified CV accuracy of 0.81710 (81.71%)** (+31.35 percentage points over the 50.36% majority-class baseline).
* **Kaggle Public Leaderboard Score:** **0.80266** (verified in `submissions/kaggle_score.png`).

---

## Dataset Source

* **Kaggle Competition:** [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) (8,693 training passengers and 4,277 test passengers).

---

## Use of AI Tools

* **Google Gemini** was used during this project primarily for structuring and formatting data visualizations (**Matplotlib** and **Seaborn**), clarifying machine learning concepts around **5-fold Stratified Cross-Validation**, **`GridSearchCV` hyperparameter tuning**, and permutation feature importance, and organizing this **`README.md`** documentation. No public Kaggle notebooks were copied.