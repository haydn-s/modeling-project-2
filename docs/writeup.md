# Clinical Trial Outcome Prediction

AIPI 520, Modeling Project 2 · Team 9: Haydn Stucker, Sabrina Grewal

## 1. Objective

Our objective was to use a clinical trial's design, disease, and eligibility information to predict the probability that it succeeds. These estimates could help research teams prioritize trials for review. We modeled phases I, II, and III separately because their objectives, populations, and observed success rates differ.

We compared regularized logistic regression, XGBoost, and random forest to determine whether nonlinear models improved on an interpretable baseline. We also tested whether disease codes and eligibility text added predictive information beyond structured registry fields. The emphasis was on estimating probabilities and evaluating generalization to later trials.

## 2. Data

We combined ClinicalTrials.gov registry records with the Trial Outcome Prediction (TOP) benchmark released with HINT. The [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api) allowed targeted retrieval of records for TOP's 11,601 unique trial identifiers, avoiding a full-registry download. Requests contained up to 200 identifiers, requiring 59 batches. All requested records were retrieved, all were interventional studies, and every supplied label matched the cohort.

The processed datasets use the November 22, 2026 snapshot. The raw file was accidentally replaced by a November 25 download; the [provenance record](../data/README.md#provenance) documents this change. Comparing extracted features confirms identical registry feature values for all 11,601 trials. The processed datasets remain unchanged, and their manifests still record the original file's hash.

Modeling uses an explicit feature allowlist from the saved records. Status, termination reasons, results, registry dates, and enrollment are excluded to reduce the risk of learning information about an already-known outcome.

## 3. Labeling

We used existing labels because registry completion alone does not establish clinical success. In [Fu et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC9024011/), success means meeting the trial's primary endpoints; failure means not meeting them. TOP's binary labels were manually curated by an internal IQVIA team. We retained these labels rather than deriving a target from study status.

TOP's training and validation trials completed before January 1, 2014; test trials started in 2014 or later. Training and validation are a random 90/10 division of the earlier cohort. This separation evaluates transfer from earlier to later trials, although it does not ensure that our downloaded features existed at prediction time.

The phase I, II, and III datasets contain 1,788, 6,105, and 4,584 trials, respectively. Their total exceeds 11,601 because 876 trials belong to two phases. The loader verifies consistent labels across phases and rejects any trial appearing in one phase's test set and another's training or validation set.

| Phase | Train | Validation | Test | Success, train + validation | Success, test |
| --- | ---: | ---: | ---: | ---: | ---: |
| I | 1,044 | 117 | 627 | 56.8% | 55.3% |
| II | 4,005 | 446 | 1,654 | 47.7% | 55.5% |
| III | 3,094 | 344 | 1,146 | 65.4% | 75.0% |

The higher test success rates in phases II and III indicate a distribution change relevant to probability calibration.

## 4. Data pipeline and features

The pipeline validates trial identifiers, extracts typed features from the saved JSON records, filters the cohort, and joins labels by identifier. It writes feature and labeled tables, a cohort audit, unmatched-label records, and a manifest with counts and file hashes. Duplicate identifiers, invalid labels, and empty joins fail explicitly. Outcome-related label-source columns remain outside the model matrix.

Registry predictors describe allocation, masking, intervention model, purpose, sponsor class, phase, conditions, intervention types, sex eligibility, healthy-volunteer eligibility, age limits, and arm count. These capture differences in study design, target populations, and sponsorship that may be associated with outcomes. TOP adds ICD-10 chapters and three-character disease categories, which group related conditions, plus eligibility criteria text describing patient selection.

Single-valued categories use one-hot encoding, with a missing-value token and pooling of categories appearing in fewer than ten fitting trials. Multi-valued fields become binary indicators for values appearing in at least ten fitting trials; rarer and unseen values are ignored. Numeric fields use median imputation, missingness indicators where needed, and standardization.

Eligibility text becomes TF-IDF features for words and two-word phrases, excluding English stop words. Terms must appear in at least ten fitting trials and no more than 90% of them; the vocabulary is capped at 5,000 terms. Truncated SVD reduces this representation to 50 standardized components. Every learned preprocessing step is fitted within each training fold, then applied unchanged to its held-out rows.

We retained two builds: `top_2026-11-22` with registry features and `top_2026-11-22_v2` with TOP features added (the enriched build). The [repository README](../README.md#baseline-models) report that ICD codes and criteria text improved cross-validated log loss, while drug names and counts of listed criteria did not. Detailed ablation scores were not retained, so the quantitative comparison below uses the two saved builds.

## 5. Models

Logistic regression provides a linear model of log-odds with coefficients that can be inspected. L2 regularization limits large coefficients in a feature set containing correlated and sparse predictors. XGBoost sequentially adds trees to capture nonlinear relationships and interactions. Random forest averages trees trained on bootstrap samples, with a random subset of features considered at each split, offering a different way to control variance. Classes were not reweighted; preserving the observed training prevalence supports probability estimation but does not guarantee calibration.

The initial registry-only experiment selected logistic regression's regularization and XGBoost's chain length by validation log loss. Selected boosting lengths were 50, 100, and 400 trees for phases I–III, showing why additional trees should be evaluated rather than assumed to help.

The final comparison used stratified five-fold cross-validation over training and validation combined. Pooling the earlier cohort gives more stable selection than relying on the small validation sets, particularly phase I's 117 trials. We searched 11 logistic regression strengths, 30 XGBoost configurations at eight chain lengths from 10 to 1,600 trees, and 20 random forest configurations with 500 trees each. Searches varied tree depth, learning rate, subsampling, feature sampling, leaf constraints, and regularization as appropriate.

Each model's settings minimized pooled out-of-fold log loss before refitting on all earlier trials. On the enriched build, tuning selected logistic regression C values of 0.03, 0.03, and 0.1, and XGBoost lengths of 400, 800, and 400 trees.

## 6. Evaluation approach

Log loss was the selection metric because the objective is probability estimation: confident incorrect predictions receive a strong penalty. ROC AUC measures ranking across thresholds. PR AUC, implemented as average precision, measures precision across recall levels and depends on success prevalence. Brier score measures squared probability error. Higher AUC values are better, as are lower Brier scores and log loss.

The final comparison scores only the selected configuration of each model family on the test set. The earlier baseline also plotted test scores across chain lengths, so the test set was not wholly unseen throughout development. Its scores did not enter the implemented tuning rules, but further experimentation should use a fresh holdout.

For ROC AUC, average precision, and Brier score, 2,000 paired bootstrap resamples provide 95% percentile intervals. Each resample uses the same trials for every model. An interval for a difference containing zero means the evidence does not clearly distinguish the models; it does not establish equivalence. These intervals condition on fitted models and exclude retraining uncertainty. Log loss has no saved bootstrap interval.

We do not claim a direct HINT replication: its [published abstract](https://pubmed.ncbi.nlm.nih.gov/35465223/) reports 627, 1,653, and 1,140 test trials, compared with our 627, 1,654, and 1,146. Feature sources also differ.

## 7. Results

The enriched build's test results are shown below. Parentheses contain 95% bootstrap intervals; log loss is a point estimate. Values come from the saved [summary](../reports/models/top_2026-11-22_v2/summary.csv) and [intervals](../reports/models/top_2026-11-22_v2/test_intervals.csv).

| Phase | Model | ROC AUC | PR AUC / AP | Brier score | Log loss |
| --- | --- | --- | --- | --- | ---: |
| I | Logistic regression | 0.683 (0.641–0.722) | 0.726 (0.676–0.773) | 0.223 (0.210–0.237) | 0.637 |
| I | XGBoost | 0.663 (0.621–0.707) | 0.684 (0.630–0.739) | 0.229 (0.213–0.245) | 0.653 |
| I | Random forest | 0.673 (0.631–0.715) | 0.702 (0.647–0.753) | 0.225 (0.211–0.240) | 0.642 |
| II | Logistic regression | 0.685 (0.662–0.710) | 0.730 (0.698–0.760) | 0.223 (0.215–0.231) | 0.637 |
| II | XGBoost | 0.678 (0.653–0.703) | 0.723 (0.691–0.754) | 0.227 (0.218–0.235) | 0.645 |
| II | Random forest | 0.672 (0.648–0.698) | 0.711 (0.677–0.743) | 0.229 (0.220–0.237) | 0.650 |
| III | Logistic regression | 0.711 (0.674–0.744) | 0.868 (0.841–0.893) | 0.175 (0.163–0.187) | 0.526 |
| III | XGBoost | 0.690 (0.654–0.724) | 0.854 (0.824–0.880) | 0.180 (0.169–0.192) | 0.540 |
| III | Random forest | 0.698 (0.661–0.732) | 0.855 (0.829–0.883) | 0.174 (0.165–0.185) | 0.530 |

![Test ROC AUC and 95% bootstrap intervals for all three models in each phase](../reports/models/top_2026-11-22_v2/figures/test_roc_auc.png)

*Figure 1. Test discrimination by phase. Model comparisons use paired differences, not overlap between individual intervals.*

Logistic regression has the highest test ROC AUC and average precision and the lowest log loss in every phase, although tree models had better tuning log loss. Most [paired differences](../reports/models/top_2026-11-22_v2/test_differences.csv) include zero. Exceptions favor logistic regression: average precision against XGBoost in phases I and III, average precision and Brier score against random forest in phase II, and ROC AUC against XGBoost in phase III. The last difference, XGBoost minus logistic regression, is −0.021 (−0.039 to −0.004). Intervals are not adjusted for multiple comparisons.

Compared with the [registry-only build](../reports/models/top_2026-11-22/summary.csv), adding TOP features raised logistic regression's test ROC AUC by 0.020, 0.031, and 0.023 in phases I–III and lowered log loss in every phase. Eight of nine model–phase combinations improved on both measures; phase III XGBoost worsened on both. These are descriptive comparisons of separately tuned builds, without paired intervals for feature additions.

## 8. Interpretation

Sponsor class is a consistent predictor. Industry sponsorship has positive logistic regression coefficients of 0.467, 0.547, and 0.757 in phases I–III and receives substantial tree importance. In phase II, arm count has a positive coefficient (0.298), while disease indicators become prominent in phase III. XGBoost's largest phase III importance belongs to the neoplasms chapter. Eligibility text components also feature prominently, particularly in random forests, although impurity-based importance tends to favor continuous features such as these components.

These associations could reflect differences in resources, trial selection, disease mix, or reporting practices. They do not show that changing a sponsor or design choice would cause success. Tree importance gives no effect direction, and SVD components require inspection of their term loadings before assigning clinical meaning.

Probability calibration remains imperfect. On phase III test trials, mean predicted success was 69.9% for logistic regression, 67.1% for XGBoost, and 67.6% for random forest, versus 75.0% observed. The [calibration curves](../reports/models/top_2026-11-22_v2/figures/test_diagnostics_phase_III.png) also show departures from the diagonal. Thus, useful ranking does not make the probabilities sufficiently reliable for operational decisions without further validation and calibration.

## 9. How we applied what we learned in class

The project connects several modeling concepts to concrete decisions. We separated training, tuning, and testing roles, placed preprocessing inside the fitting process, and used a temporal test cohort to assess generalization. Regularization and rare-category filtering controlled model complexity, trading a little bias for lower variance; TF-IDF and SVD made unstructured text usable in a tabular pipeline. Comparing linear models, boosting, and bagging tested whether greater flexibility improved prediction.

We distinguished discrimination from calibration and used paired resampling to assess model differences. Better cross-validation performance did not ensure better performance on later trials. Reproducible builds, recorded settings, and automated tests made the comparisons auditable.

## 10. Limitations and next steps

The principal limitation is possible temporal leakage: registry and eligibility fields may have been edited after trial initiation. A temporal label split cannot correct this. TOP's selected, labeled cohort also limits generalization, and automatically mapped ICD codes can be noisy. Related trials may share drugs or sponsors across splits.

Next steps are to define a prediction time, obtain historical records, and evaluate on a fresh temporal holdout. We would retain complete feature ablations, assess performance across disease and sponsor groups, and fit probability calibration using development data only. The current evidence supports modest predictive value from disease and eligibility information, with regularized logistic regression remaining a strong baseline.

## References

1. Fu, T., Huang, K., Xiao, C., Glass, L. M., & Sun, J. (2022). [HINT: Hierarchical interaction network for clinical-trial-outcome predictions](https://doi.org/10.1016/j.patter.2022.100445). *Patterns, 3*(4), 100445.
2. Fu et al. [TOP benchmark and HINT source repository](https://github.com/futianfan/clinical-trial-outcome-prediction/tree/8dc0497f23fdb84e2905da7655924a91e6e79798), pinned commit `8dc0497`.
3. National Library of Medicine. [ClinicalTrials.gov API v2](https://clinicaltrials.gov/data-api/api) and [study data structure](https://clinicaltrials.gov/data-api/about-api/study-data-structure).
