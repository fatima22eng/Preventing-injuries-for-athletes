# Preventing Injuries for Athletes — Group XX

Fatima IMGHI & Anaëlle DOQUET — ESILV Machine Learning Project 2026

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook
```

Run the notebooks in this order (all paths are relative, the dataset is in the same folder):

1. `week2_IMGHI_DOQUET.ipynb`: data exploration, preprocessing pipeline, grouped train/test split, baselines (Dummy, Logistic Regression).
2. `week3_IMGHI_DOQUET.ipynb`: GridSearch of Logistic Regression, KNN, Naive Bayes and SVM; Voting, Bagging and Stacking; evaluation on the test set (about 20 minutes).
3. `week3_part2_IMGHI_DOQUET.ipynb`: statistical tests on the classes, history features, XGBoost, binary "high risk" reformulation, final comparison (about 3 minutes).

All splits and models use `random_state=42`, so the results are reproducible.

## Contents

- `notebooks/`: code and dataset (`multimodal_sports_injury_dataset.csv`, from Kaggle)
- `report/Report_Group_XX.pdf`: final report (LaTeX source in `report/latex/`)
- `ai_governance/`: `CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md`
