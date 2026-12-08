# AI_AUDIT — Flaws caught in AI outputs ("Catch & Correct")

Group 07 — Fatima IMGHI & Anaëlle DOQUET

For each flaw: what the AI produced, why it was wrong (root cause), how we caught it, how we fixed it, and how we verified the fix.

---

## A1 — Hyperparameter plot silently dropped the unweighted SVM (Fatima IMGHI)

- **Where:** `week3_IMGHI_DOQUET.ipynb`, §4.7 (first version).
- **AI output:** code that plots the CV Macro F1 of the SVM as a function of C, with one curve for `class_weight=None` and one for `class_weight="balanced"`. It selected the rows with `res["param_classifier__class_weight"].astype(str) == str(cw)`.
- **Problem:** only the "balanced" curve was drawn. The comparison with `str(None)` did not match how the `None` values were stored in `cv_results_`, so the filter returned no rows for `class_weight=None`, without any error. The plot hid the most important result of the SVM grid: the effect of class weighting.
- **How we caught it:** visual check of the figure (one of the two legend entries had no curve).
- **Fix:** explicit mapping of the parameter values before filtering (`apply(lambda v: "balanced" if v == "balanced" else "None")`), then re-execution of the notebook.
- **Verification:** both curves now appear; the unweighted SVM with C=0.1 has a Macro F1 of about 0.28 (almost the Dummy level), which we now discuss in §4.8 and in the report.

---

## A2 — Probability calibration of the SVM not grouped by athlete (Fatima IMGHI)

- **Where:** `week3_IMGHI_DOQUET.ipynb`, §5.1 (Soft Voting).
- **AI output:** `SVC(probability=True)` inside the `VotingClassifier`.
- **Problem:** (1) scikit-learn 1.9 raises a `FutureWarning`: this parameter is deprecated and will be removed in version 1.11. (2) To produce probabilities, the SVC runs an internal cross-validation (Platt scaling) that does not receive the groups, so sessions of the same athlete can be in both its internal training and calibration parts. This is a small leakage risk inside the calibration step.
- **How we caught it:** the `FutureWarning` in the execution log of the notebook, then reading the documentation of `SVC` and `CalibratedClassifierCV`.
- **Fix / mitigation:** the outer evaluation (cross-validation and test set) stays grouped, so the reported scores are measured on unseen athletes. We documented the limitation in §5.1 and in the report. A complete fix would be `CalibratedClassifierCV(SVC(), cv=<grouped splits>, ensemble=False)`; we did not implement it because Soft Voting was not among our best models (CV Macro F1 0.438).
- **Verification:** the Soft Voting test result (0.427) is consistent with its grouped CV result (0.438), so there is no sign of over-optimism.

---

## A3 — Interpretation text with numbers that did not match the final run (Fatima IMGHI)

- **Where:** `week3_IMGHI_DOQUET.ipynb`, §4.8 and §7.
- **AI output:** interpretation cells written from the outputs of a first execution, for example "its GridSearch took about 219 seconds", "trains in about 7 seconds", "about 70 and 43 seconds of training".
- **Problem:** after fixing A1, the notebook was executed again and the timings changed (about 240 s, 6 s, 68 s and 44 s). The prose no longer matched the outputs in the submitted notebook: an unsupported claim, even if small.
- **How we caught it:** systematic comparison of every number in the markdown cells with the outputs of the final execution.
- **Fix:** we rewrote the timing sentences with values from the final run, and used rounded wording for values that change between runs ("about 4 minutes" instead of an exact number of seconds). We also checked that all performance scores (which do not depend on timing) were identical between the two runs, thanks to `random_state=42`.
- **Verification:** every number in the observations of the Week 3 and Week 3 part 2 notebooks and in the report was checked against the final outputs.

---

## A4 — AI audit based on an outdated version of our notebook (Fatima IMGHI)

- **Where:** first review of the project by the AI (chat, before Week 3).
- **AI output:** "three points to fix": the `dropna()` that removes 17% of the rows, `session_id` kept as a feature, and the non-stratified `GroupKFold`.
- **Problem:** the AI reviewed an early draft notebook (`Untitled_anaelle.ipynb`) and not our submitted Week 2 notebook, where the first two points were already fixed (median imputation in the pipeline, `session_id` removed). Following the advice blindly would have meant "fixing" code that was already correct, and the review missed the real state of the project.
- **How we caught it:** we compared the AI's review with our Week 2 notebook and gave it the correct file.
- **Fix:** the AI's later work starts from the Week 2 notebook. Only the third point (switch to `StratifiedGroupKFold`) was still relevant; we applied it in Week 3 and checked the class proportions of each fold (§0.2).
- **Verification:** Week 3 §0.1 reproduces the Week 2 split exactly (12,249 / 3,171 sessions, 0 overlapping athletes).

---

## A5 — Dropping rows and keeping `session_id` as a feature (Anaëlle DOQUET)

- **Where:** early draft notebook (`Untitled_anaelle.ipynb`), sections 2 and 3.
- **AI output:** it suggested to do `df = df.dropna()` before modeling, and a feature matrix that only removed `injury_occurred` and `athlete_id`
- **Problem:**
  1. `dropna()` removed 2,691 rows (17.45% of the data: 15,420 → 12,729 sessions). It throws away a lot of information, and the six features with missing values (2.3% to 4.1% each) did not justify deleting whole sessions.
  2. `session_id` stayed in the features. It is only a session counter (1 to 101), not a measurement of the athlete, so the model could learn a meaningless pattern from the order of the sessions.
- **How we caught it:** by comparing the row count before and after cleaning, and by reviewing the list of features used by the model, we saw it removed a lot of rows and didn't delete the feature `session_id`.
- **Fix (Week 2 notebook):** median imputation with `SimpleImputer` inside the ColumnTransformer / Pipeline, so the medians are computed on the training part of each fold only; `athlete_id` and `session_id` removed from `X`, with `athlete_id` kept separately as the grouping variable.
- **Verification:** the Week 2 notebook keeps all 15,420 sessions, the preprocessing is refitted in every fold through `cross_validate(..., groups=groups_train)`, and the saved `train_set.csv` / `test_set.csv` no longer contain `session_id`.

