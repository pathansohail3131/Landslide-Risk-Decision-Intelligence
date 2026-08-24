# SHAP Explainability — Results & Discussion Narrative
## Multi-Model Decision Intelligence System for Landslide Risk Management
### Uttara Kannada District, Karnataka

---

## 1. Overall Cross-Model Convergence

SHAP-based explainability was applied across all five base learners (Random Forest,
XGBoost, CatBoost, SVM, ANN) to assess feature importance both individually and
comparatively. Distance to road (`dist_road`) emerged as the dominant predictor
across every model, indicating strong and consistent agreement across
architecturally diverse learners (tree-based, kernel-based, and neural). This
convergence increases confidence that the signal reflects a genuine, robust pattern
in the underlying data rather than an artifact of any single algorithm.

## 2. The Road-Distance Caveat

This factor's dominance must be interpreted cautiously. Landslide inventory records
sourced from field-validated surveys, including the Bhusanket-derived inventory used
in this study, are known to exhibit accessibility bias, wherein events near
accessible roads are more readily documented than events in remote terrain. The
observed relationship between `dist_road` and predicted susceptibility (median 30m
for landslide points vs. 613m for non-landslide points) is consistent with both a
genuine road-cutting destabilization mechanism — a well-documented trigger in
Western Ghats terrain — and an inventory sampling artifact; the two cannot be fully
disentangled with the available data.

## 3. Model-Family Divergence (Multi-Layer Explainability)

Beyond the shared top predictor, model families diverged meaningfully in their
attention to secondary factors:

- **TWI (Topographic Wetness Index):** SVM and ANN assigned substantially greater
  importance (normalized 0.50 and 0.41) than any tree-based model (0.02–0.07),
  suggesting these models captured non-linear drainage-related interactions that
  split-based tree learners represented differently, likely through correlated
  proxies such as SPI and dist_drainage.
- **dist_fault:** SVM assigned markedly higher weight (0.91) than other models
  (0.17–0.25) to the DEM-derived structural lineament proxy.
- **lithology:** ANN alone assigned substantial weight (0.62) relative to all other
  learners (0.05–0.12).

This divergence supports the rationale for a stacked ensemble architecture:
individual base learners attend to genuinely different aspects of the feature
space, providing complementary rather than fully redundant signal.

## 4. Convergent Physical Drivers

In contrast, slope, rainfall, and SPI showed comparatively stable, moderate
importance across all five models, indicating that these physically fundamental
landslide-conditioning factors were consistently recognized regardless of learning
algorithm — a reassuring signal that the ensemble is capturing genuine
geomorphological relationships rather than fitting to noise.

## 5. Lithology: Raw Rate vs. Model-Attributed Importance

Lithology's relationship with predicted susceptibility proved more nuanced than
initial exploratory analysis suggested. While the unclassified/coastal lithology
category (value = -1, comprising 3.2% of the dataset) showed an elevated raw
positive rate during exploratory data analysis (27.4% versus an 8.4% dataset-wide
average), SHAP analysis indicated its independent contribution to model output,
once other correlated factors were accounted for, was only mildly positive (mean
SHAP = +0.030). The more substantial lithology signal came from classes 3 and 4,
which showed strongly protective (risk-reducing) contributions (mean SHAP = -0.565
and -1.225 respectively). This divergence between raw label-rate association and
model-attributed importance illustrates a general caution in susceptibility
mapping: univariate exploratory statistics and multivariate model explanations can
highlight different aspects of the same factor, and both should be considered
before drawing causal conclusions.

## 6. Meta-Learner SHAP: Ensemble-Level Attribution

At the ensemble level, meta-learner SHAP analysis confirmed that the Logistic
Regression stacking layer's reliance on each base learner's predictions directly
tracked each learner's individual predictive strength:

| Base Model | Mean \|SHAP\| | Meta-Learner Coefficient |
|---|---|---|
| CatBoost | 0.313 | 1.455 |
| XGBoost | 0.271 | 1.324 |
| Random Forest | 0.228 | 1.232 |
| SVM | 0.182 | 0.635 |
| ANN | 0.143 | 0.553 |

This exact ordering match between SHAP contribution and fitted coefficients
indicates the stacking mechanism weighted base learners sensibly rather than
arbitrarily, lending confidence to the ensemble's internal logic — even though the
stacked ensemble's raw AUC-ROC (0.9225) did not exceed standalone CatBoost (0.9329)
on the held-out test set, attributable most plausibly to the high correlation among
the three tree-based learners (0.94–0.97) limiting the diversity available for the
meta-learner to exploit.

---

## Supporting Artifacts (saved to .\results\shap\ and \figures\)

- `catboost_shap_importance.csv`, `xgboost_shap_importance.csv`, `rf_shap_importance.csv`
- `svm_shap_importance.csv`, `ann_shap_importance.csv`
- `cross_model_shap_comparison.csv` (3 tree models)
- `full_5model_shap_comparison.csv` (all 5 models, normalized)
- `meta_learner_shap_importance.csv`
- `lithology_shap_breakdown.csv`
- `catboost_shap_beeswarm.png`, `catboost_shap_bar.png`
- `dist_road_dependence_plot.png`
- `cross_model_shap_grouped_bar.png`