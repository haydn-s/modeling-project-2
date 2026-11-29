# Clinical Trial Outcome Prediction

AIPI 520, Modeling Project 2 · Team 9: Haydn Stucker, Sabrina Grewal

<!--
  SCAFFOLD: headings and guidance only. Delete each comment once its section is written.

  Course guidelines (Project 2 slides, "Deliverables"):
  - Writeup, 2-4 pages: our approach to the problem, and how we applied what we learned in class.
  - It can be the README or a separate doc (we use this file).
  - NO AI USE ALLOWED FOR THE WRITEUP. Every sentence below the headings must be our own.

  Length: 2-4 pages is about 1,000-2,000 words. The word budgets below add up to about 1,700.
  Figures and tables take space, so plan on two or three at most.

  The presentation covers: objective, data used, labeling approach, data pipeline, features,
  models, evaluation approach, performance, and interpretation, and explains the decisions we
  made and why. The sections below follow that order, so the writeup and the slides tell the
  same story.
-->

## 1. Objective

<!--
  ~150 words.
  - What we predict, for whom, and why it matters.
  - The prediction target: the probability that a trial succeeds.
  - What we evaluate per phase (I, II, III), and why we model each phase separately.
-->

## 2. Data

<!--
  ~200 words.
  - Source: the ClinicalTrials.gov API v2. Why the API rather than the full download.
  - What we pulled: the trials in TOP, the snapshot date, and how many records we got.
  - What each record has, and what we kept.
  Sources in the repo:
  - data/README.md (snapshot record)
  - README.md, "Getting data from ClinicalTrials.gov" and "Building the TOP labeled datasets"
-->

## 3. Labeling

<!--
  ~200 words.
  - Why we used an existing labeled set (TOP, from the HINT paper) instead of labeling trials ourselves.
  - What success and failure mean in TOP, and where the labels come from.
  - The train / valid / test split by date, and what that tests (train on the past, predict the future).
  - Trials in two phases (phase 1/2, 2/3): how we kept them out of one phase's test set and another's training set.
  - Class balance per phase.
  Sources in the repo:
  - src/trial_outcome/data/top.py, src/trial_outcome/labeling.py
  - data/interim/top_labels/phase_{I,II,III}.csv (local only, not in git)
-->

## 4. Data pipeline and features

<!--
  ~300 words.
  - The pipeline from raw snapshot to model matrix, and why every step is fitted on training data only (leakage).
  - Feature groups and why each one could predict the outcome:
    registry design and eligibility fields, ICD-10 chapters and categories, eligibility criteria text (TF-IDF + SVD).
  - Encoding choices: one-hot with missing as a category, multi-valued columns, minimum counts,
    median imputation with missing indicators, standardization.
  - Features we tried and dropped (TOP drug names, counts of listed criteria), and the evidence.
  - The two builds: registry-only (top_2026-11-22) and with TOP features (top_2026-11-22_v2).
  Sources in the repo:
  - src/trial_outcome/data/pipeline.py, features.py, preprocessing.py
-->

## 5. Models

<!--
  ~250 words.
  - Why these three: regularized logistic regression, XGBoost, random forest.
    What each brings (interpretability and calibration, boosting, bagging).
  - The baseline step: logit vs. XGBoost chain lengths, chosen by validation log loss.
  - Tuning: what was searched for each model, and why cross-validation over train + valid
    instead of the small valid split alone.
  Sources in the repo:
  - src/trial_outcome/modeling.py, baseline.py, tuning.py
  - reports/baseline/top_2026-11-22/ (chain-length curves)
  - reports/models/top_2026-11-22_v2/tuning_<model>_phase_<P>.csv
-->

## 6. Evaluation approach

<!--
  ~200 words.
  - Why log loss for model selection, and why we also report ROC AUC, PR AUC, and Brier score.
  - Why the test split is scored once, only for the selected models.
  - Paired bootstrap intervals (2,000 resamples) and what an interval that includes 0 means.
  - How this compares with HINT's reported results on the same test trials, if we compare.
  Sources in the repo:
  - src/trial_outcome/evaluation.py, compare.py
-->

## 7. Results

<!--
  ~200 words, plus one table and one figure.
  - Table: test scores per phase and model, with 95% intervals.
  - Which differences the test set can and cannot show.
  - What the TOP features added (compare the two builds).
  Sources in the repo:
  - reports/models/top_2026-11-22_v2/summary.csv, test_intervals.csv, test_differences.csv
  - reports/models/top_2026-11-22/ (registry-only build, for the comparison)
  Candidate figures (paths relative to this file):
  - ../reports/models/top_2026-11-22_v2/figures/test_roc_auc.png
  - ../reports/models/top_2026-11-22_v2/figures/test_diagnostics_phase_<P>.png (ROC / PR / calibration)
-->

## 8. Interpretation

<!--
  ~200 words.
  - Which features drive the predictions, and whether the models agree on them.
  - Whether the drivers make clinical sense, and where they might reflect bias in the registry or the labels.
  - Calibration: can the predicted probabilities be read as probabilities?
  Sources in the repo:
  - reports/models/top_2026-11-22_v2/logit_coefficients_phase_<P>.csv
  - reports/models/top_2026-11-22_v2/importances_{xgboost,random_forest}_phase_<P>.csv
-->

## 9. How we applied what we learned in class

<!--
  ~150 words. The guidelines ask for this explicitly, so it gets its own section
  even if sections 3-8 already mention the concepts.
  - Which class concepts shaped which decisions, in our own words.
  - Places where we chose one method over another because of something from class.
-->

## 10. Limitations and next steps

<!--
  ~100 words.
  - Weaknesses of the data, the labels, or the evaluation.
  - What we would try with more time.
-->

## References

<!--
  - The HINT paper that released TOP (Fu et al., 2022, Patterns)
  - ClinicalTrials.gov API v2
  - Libraries we relied on, if the course expects them cited
-->
