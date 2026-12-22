# Spaceship Titanic — Binary Classification Pipeline

**Authors:** Anna Astvatsatryan, Nane Stepanyan

**Supervisor:** Varazdat Avetisyan

**Project Type:** Study Project (End-to-End Machine Learning Classification Pipeline + Web Scraping Module)

## Overview

This is a **study project supervised by Varazdat Avetisyan**, building an end-to-end supervised machine learning classification pipeline predicting whether passengers aboard the *Spaceship Titanic* were transported to an alternate dimension (`Transported`) during a spacetime anomaly.

The workflow covers domain-driven missing-value imputation (using `CryoSleep`, passenger group IDs, and cabin/planet rules), feature engineering, one-hot encoding, 5-fold stratified cross-validation across five classification families, hyperparameter tuning via `GridSearchCV`, out-of-fold ensemble evaluation, error analysis, and Kaggle leaderboard submission—alongside a standalone Instagram web scraping module:

* **`scraping/`:** Standalone data collection module using `instaloader` and Mozilla Firefox session cookies to collect public posts from **`@nasa`** into `nasa_raw.csv`.

---

## Project Structure

```text
SPACESHIP-TITANIC/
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
├── scraping/
│   ├── nasa_scraping.ipynb                   # Instaloader scraper using Firefox session cookies
│   └── nasa_raw.csv                          # Scraped public Instagram posts dataset (@nasa)
├── submissions/
│   ├── submission_spaceship.csv              # Final Kaggle test predictions (4,277 rows: PassengerId, Transported)
│   └── kaggle_score.png                      # Screenshot of Kaggle public leaderboard submission score
├── .gitignore
└── README.md
```

---

## How to Run the Classification Notebooks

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

## How to Run the Web Scraping Module (`scraping/`)

The `scraping/` folder contains the Instagram scraper notebook, which collects public posts from **`@nasa`** and saves/appends them directly to **`scraping/nasa_raw.csv`**.

### Prerequisites (Important)

* **Mozilla Firefox is required:** Install standard **Mozilla Firefox** (Windows, macOS, or Linux including standard/Snap/Flatpak profiles; forks like LibreWolf or Waterfox are not scanned automatically).
* **Log in first:** Open a **normal (non-Private)** Firefox window, log into **`instagram.com`**, and wait a few seconds (or briefly close Firefox) so cookies flush to `cookies.sqlite`.

### Steps to Run

1. Open the scraping notebook inside `scraping/` in Jupyter.
2. Run **Cell 1** to install/upgrade `instaloader` and dependencies (restart the kernel if prompted).
3. In **Cell 2**, change `LOGIN_USERNAME` to **your own** Instagram username (the account logged into Firefox), then run Cell 2. It reads your local Firefox cookies and creates a reusable `.session` file.
4. Run **Cell 3** to scrape posts. It automatically loads existing rows from `nasa_raw.csv`, skips duplicates, checkpoints every 25 posts, and saves directly into `scraping/nasa_raw.csv`.

### Security Note

> **Never commit `*.session` or `resume_*.json` files to GitHub.** Session files contain live Instagram login cookies. Ensure your `.gitignore` includes:
>
> ```gitignore
> *.session
> resume_*.json
> .ipynb_checkpoints/
> .venv/
> ```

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
* **Kaggle Public Leaderboard Score:** `[YOUR_KAGGLE_SCORE]` (verified in `submissions/kaggle_score.png`).

---

## Dataset Sources

* **Kaggle Competition:** [Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic) (8,693 training passengers and 4,277 test passengers).
* **Instagram Public Profile:** `@nasa`, collected via `instaloader` into `scraping/nasa_raw.csv`.

---

## Acknowledgments

* Supervised by **Varazdat Avetisyan** as part of an applied machine learning study project.

---

## AI Assistance

* **Google Gemini** supported this project with refining **Matplotlib** and **Seaborn** visualizations, reviewing concepts (**5-fold Stratified Cross-Validation**, **`GridSearchCV`**, and permutation feature importance), troubleshooting the **Instaloader** session workflow, and structuring the **`README.md`**.
<<<<<<< HEAD

=======
>>>>>>> 56417ff0285b3f617dd3fc555879682d72e3db0c
