# PROMPT_LOG — High-stakes interactions with AI tools

Group 07 — Fatima IMGHI & Anaëlle DOQUET

Tool used: Claude (Anthropic), in a Claude project that contained the course material (lessons, labs, `Project-Guidelines-ML-2026.pdf`, `PROJECT BRIEF GOVERNANCE POLICY.pdf`), our project specification and our Week 2 notebook. The original prompts were written in French; they are copied as they were sent, with an English translation.

For each entry, we document the prompt, the context and constraints given to the AI (data schema, leakage boundaries, statistical assumptions), what the AI produced, and how we verified it.

---

## P1 — Applying Lab 6 to the project: grid search, metric and cross-validation (Fatima IMGHI)

**Prompt (French):** « il y avait une consigne dans le dernier lab concernant le projet »
*Translation: "there was an instruction in the last lab about the project".*

**Context given:** Lab 6 (GridSearch and Ensemble Learning), our project specification (target with 3 imbalanced classes, repeated sessions per athlete) and the course guidelines.

**Constraints that the answer had to respect (from our specification):** no athlete shared between training and validation; Macro F1 instead of accuracy because of the 64/21/15% imbalance; preprocessing fitted inside each fold.

**AI output:** a plan to apply Part II of Lab 6: `GridSearchCV` with `StratifiedGroupKFold` and `groups=groups_train`, `scoring="f1_macro"`, the scaler inside a `Pipeline`, `class_weight="balanced"` in the grids, soft voting with `SVC(probability=True)`, and a warning that `StackingClassifier` does not accept groups (so its internal folds must be built by hand).

**Decision and verification:** we adopted this protocol. We checked in the scikit-learn documentation that `StackingClassifier.fit` has no `groups` argument, and we verified in Week 3 (§0.2) that every validation fold contains 63.6–64.0% of Class 0.

---

## P2 — Week 3 modeling notebook, same split and style as Week 2 (Fatima IMGHI)

**Prompt (French):** « je dois faire tous le reste pour machine learning, en gardant le même esprit et les mêmes manière d'écrire dans nos anciens livrables » (then the Week 2 notebook was attached)
*Translation: "I have to do all the rest for machine learning, keeping the same spirit and the same way of writing as in our previous deliverables".*

**Context given (data schema):** the Week 2 notebook, which defines the features (23 numerical, 3 categorical), the target, the grouping variable `athlete_id`, the removal of `athlete_id` and `session_id` from the features, the `GroupShuffleSplit` (80/20, `random_state=42`) and the preprocessing `ColumnTransformer`.

**Constraints:** reuse exactly the same split and preprocessing; tune LR, KNN, Naive Bayes and SVM with grouped CV; apply Voting, Bagging and Stacking (Lab 6); evaluate once on the test set; report uncertainty.

**AI output:** `week3_IMGHI_DOQUET.ipynb` (GridSearch, ensembles, test evaluation with athlete-level bootstrap confidence intervals, interpretation cells).

**Verification:** we ran the notebook end to end. The split gives the same 12,249 / 3,171 sessions and 124 / 32 athletes as Week 2, with 0 overlapping athletes; the Week 2 baselines give the same test scores (Macro F1 0.4356 for the balanced Logistic Regression). We found errors in the first version (see AI_AUDIT A1 and A3).

---

## P3 — Class 1 analysis, history features and XGBoost (Fatima IMGHI)

**Prompt (French):** « fais la suite »
*Translation: "do the next part".*

**Context given:** the Week 3 results (Class 0 and Class 1 rows identical in all confusion matrices) and the next steps written at the end of Week 3: test whether Class 1 is predictable, add history features, test an algorithm outside the course justified by a paper.

**Constraints that we checked in the output:**
- Statistical tests: non-parametric (Mann-Whitney U, no normality assumption), Bonferroni correction for 23 tests, computed on the **training set only**.
- Permutation test: labels permuted **within athletes** (`groups` in `permutation_test_score`).
- History features: computed within each athlete with `shift(1)` (past sessions only), never using the target; `session_id` used only to sort.
- XGBoost: no `class_weight` for multiclass, so balanced `sample_weight`, split per fold by `GridSearchCV`.
- References: must be real papers.

**AI output:** `week3_part2_IMGHI_DOQUET.ipynb`.

**Verification:** we checked the three references (Chen & Guestrin 2016; Gabbett 2016; Rossi et al. 2018) on arXiv, PubMed/PMC and the PLoS ONE page. We checked that `df_hist` has the same target order as `df` (assert in §9.1) and that the first session of each athlete has an empty `_prev` value (table in §9.1).

---

## P4 — Final report and governance files (Fatima IMGHI)

**Prompt (French):** « fais la suite »
*Translation: "do the next part".*

**Context given:** the three executed notebooks, the report structure of `Project-Guidelines-ML-2026.pdf` and the rubric of `PROJECT BRIEF GOVERNANCE POLICY.pdf`.

**Constraints:** report in English (grade divided by 2 otherwise), LaTeX, every number must come from a notebook output, uncertainty and failure modes must be discussed. The report template asks for outliers and over/underfitting, so the AI first added two code sections to the part 2 notebook (§0.2 outliers, §12.3 train vs. validation scores) instead of writing these numbers without code.

**AI output:** `report/latex/Report_Group_07.tex` and the compiled PDF; drafts of these governance files.

**Verification:** we compared every table of the report with the notebook outputs and re-read the governance entries to make sure they describe what really happened.

---

## P5 — Preprocessing and grouped split for the baselines (Anaëlle DOQUET)

**Prompt:** « comment avoir un split interessant pour l'entrainement et le test des baselines pour cette base de données »
*Translation:* "How to have an interessant split for the training and the test of the baselines for this database".

**Tool used:** ChatGPT

**Context given:** the dataset structure (15,420 sessions, 156 athletes with about 100 sessions each, 29 columns, target `injury_occurred` with 3 imbalanced classes: 64/21/15%).

**Constraints the answer had to respect:**
- split the data by athlete (`athlete_id` as groups), so that no athlete is in both training and test sets;
- remove identifiers (`athlete_id`, `session_id`) from the features;
- handle missing values inside the pipeline, fitted on training data only;
- evaluate with Macro F1 and Balanced Accuracy, not accuracy alone.

**AI output:** recommandations:
- 80% training/20% testing;
- split by `athlete_id` using `GroupShuffleSplit` and keep all sessions from the same athlete in one set;
- remove `athlete_id` and `session_id` from the features.

**Decision and verification:** we used `GroupShuffleSplit` (80/20, random_state=42) and checked the result: 12,249 training sessions (124 athletes) and 3,171 test sessions (32 athletes), with 0 overlapping athletes. The class proportions stay close (63.8/21.2/15.0% in training vs. 64.8/20.3/14.9% in test). The Dummy baseline gives a CV Macro F1 of 0.2596, as expected for a model that always predicts Class 0.


---

## Reflection on our prompting

Our prompts P1–P4 were short. The constraints did not come from the prompt text itself but from the documents we gave as context (specification, Week 2 notebook, guidelines). Ruta et al. (2025) show that explicit prompts that name the test, the assumptions and the fallback are much more reliable. Looking back, writing these constraints directly in the prompt (for example: "use StratifiedGroupKFold with groups=athlete_id; fit the imputer and scaler inside the pipeline; optimize f1_macro; never use session_id as a feature") would have prevented some of the errors listed in AI_AUDIT.md and made the AI's assumptions easier to check.
