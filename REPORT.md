# Reading nuclear morphology: how much complexity earns its place?

## Abstract and question

Can additional morphology proxies, flexible classifiers, or selective prediction improve on a scaled linear model without disguising sampling uncertainty? On the historical Wisconsin Diagnostic data, standard logistic regression correctly classified 111 of 114 prespecified holdout observations. Two malignant masses were missed. The strongest development models were also linear; the ranking changed with resampling. Referring uncertain cases reduced the number of automatic decisions, but did not eliminate incorrect confident decisions.

## Biomedical background and data

These inputs are nuclear morphology summaries from digitized fine-needle aspirates, not pixel data, genomic markers or longitudinal observations. Size and boundary irregularity offer a plausible biological reason for separation, but these observational data cannot establish why a particular mass was malignant. See the [data card](DATA_CARD.md) for measurement definitions, provenance and compatibility. The local audit confirmed 569 rows, 30 numeric predictors, no duplicate IDs or missing measurement values, 357 benign and 212 malignant records. The ID, target, and trailing blank field never enter the model.

## Experimental design

1. Freeze the 114-row stratified holdout (seed 133), then reserve 91 more for conformal calibration. Use the remaining 364 for development. Everyone predicts the same rows in each outer fold.
2. Primary comparison: 44 model/pipeline configurations, three outer folds, two shuffled inner folds for tuned families. Fixed configurations require no inner search. Primary objective: average precision (AP). This is the stepwise precision-weighted gain in recall, not trapezoidal interpolation. No held-out label is used to choose features, scales or hyperparameters.
3. Withhold judgment about any tiny rank advantage. The predeclared reference-retention tolerance is 0.005 AP. Decide on the family before touching holdout scores. Refit the selected family on development only. Select the threshold using its out-of-fold scores; calibrate prediction sets on the untouched 91. Do not refit afterward.
4. Secondary development-only study: 46 configurations, 5 outer folds repeated twice, three inner folds for tuned models; RFECV and sequential selection added. This is a sensitivity check on the development ranking, not a second independent test or a reason to switch the frozen release.
5. Fit imputation, scaling, selection, resampling and final estimators inside pipelines. Stacking learns from cross-fitted base predictions. Sigmoid/isotonic comparators wrap entire raw-input pipelines. Added ratios are deterministic; missing/undefined proxy values are imputed from the fitting fold. No full-data EDA ranking is used to select predictive inputs.

## Exploratory findings: separation and redundancy

- On development rows, worst perimeter had rank-biserial effect 0.957 (malignant minus benign direction). Its median difference had a within-class bootstrap 95% interval of 42.5–58.7 source-scale units. Worst radius and worst area had effects around 0.948. Mean fractal dimension and smoothness SE had effects close to zero. A weak marginal effect does not rule out interactions.
- 26/30 Mann–Whitney comparisons survived within-family Benjamini–Hochberg correction at 5%. The feature table also gives Welch tests with a separate FDR correction, standardized mean and rank effects, mutual information, point-biserial correlations and median-difference intervals. Direction and overlap matter more than a significance count.
- Malignant-group SD exceeded benign-group SD for 24/30 features. These are scale-dependent descriptive comparisons; not proof of greater intrinsic heterogeneity. Across feature columns, 398 development entries exceeded Tukey fences; these are not 398 patients and none were removed.
- Mean perimeter and mean radius had VIFs above 4,400; the standardized design condition number was 354. Multiple summaries encode the same underlying size. Independent permutation and SHAP conventions can assign different credit to substitutes.
- Two PCA axes retained 63.7% of development variance. Diagnosis silhouette was 0.432 for PCA versus 0.484 for UMAP. Both maps show structure and overlap. UMAP preserves local neighborhoods rather than calibrated distances; neither silhouette is diagnostic accuracy. These are exploratory in-sample embeddings, not a validation study.

![Development PCA and UMAP](runs/diagnostic-v1/eda/projection.png)

## Modeling, tuning and ablation

The registry includes a prior dummy, penalized logistic models, LDA/QDA, naïve Bayes, KNN, three kernel choices, single trees, forests, extra trees, several boosted models including XGBoost, LightGBM and CatBoost, a small MLP, voting and stacking. Hyperparameters, training pipeline and bounds are executable in [candidates.py](candidates.py). Grid search is exhaustive **within small documented grids**, not an unbounded Optuna sweep. Training and per-row batch inference time appear in each fold record; the former includes inner search where applicable. They are machine-dependent, not latency guarantees. The MLP reached its iteration cap in at least one fit; its comparison is budget-limited.

| Primary development method | Mean AP | Mean Brier (lower better) | Interpretation |
|---|---:|---:|---|
| Prior only | 0.3736 | 0.2340 | No discrimination; prevalence sets the AP reference |
| Unscaled LR | 0.9906 | 0.0340 | Dropping scaling impaired both summaries |
| Standard L2 | 0.9954 | 0.0212 | Prespecified interpretable reference |
| Sparse selection + LR | 0.9976 | 0.0198 | Highest primary AP; insufficient margin to replace reference |
| Original + 20 proxies | 0.9959 | 0.0195 | Small nominal gain, 50 inputs |
| Five MI-ranked features | 0.9861 | 0.0392 | Fixed small panel loses useful information |
| LR + SMOTE | 0.9951 | 0.0233 | Slightly higher recall but lower specificity than standard L2 |
| Soft voting | 0.9951 | 0.0232 | No clear improvement from averaging |
| Stacking | 0.9952 | 0.0202 | Slight Brier change; requires more fitting and explanation |

**How much evidence for improvement?** Repeated-fold mean AP was 0.99785 for L1 versus 0.99606 for standard L2. Paired delta +0.00179; approximate overlap-corrected 95% interval −0.00114 to +0.00471. The estimator uses fold-difference variance multiplied by (1 / number of folds evaluated + validation/train size ratio), not an independent-fold standard error. Intervals are exploratory, not simultaneous across 46 comparisons. The fixed holdout reference and selected model are literally the same estimator family/configuration, so the paired bootstrap AUC difference of zero adds no evidence. There is no independent comparison supporting a unique best family.

**Feature engineering and selection.** Worst/mean ratios, SE/mean ratios, differences and shape interactions are proxies computed from aggregates; they are not single-cell circularity or measurement error. A near-zero denominator yields a missing proxy, not an arbitrarily huge ratio. The sparse selector retained 7.1 features on average in repeated folds: mean concave points, worst radius, texture, smoothness and symmetry appeared in all ten. Worst perimeter appeared in only two despite its large univariate effect. Repeated-fold sparse AP differed from reference by +0.00012 (interval −0.00332 to +0.00356). Investigate acquisition burden before offering a reduced panel; fewer transformed columns do not prove fewer physical measurements are needed.

**Cost, optimization and complexity.** The [objective comparison](runs/diagnostic-v1/diagnostics/objective_sensitivity.csv) evaluates six LR settings per inner fold against AP, ROC AUC, balanced accuracy, F2 and maximum sensitivity subject to ≥90% specificity. Changing the search score can change default-threshold recall; an inner-fold constrained objective does not constrain outer-fold outcomes. Distance methods store examples; kernel models depend on support vectors; ensemble prediction aggregates many estimators; logistic prediction takes one dot product, O(number of features), with directly inspectable standardized log odds. Timings, feature counts, fold SDs, selected parameters and paired ablations are in the run directories.

**Additional optimization check.** A separate seeded RandomizedSearchCV study sampled six configurations per family in each of three development outer folds, with two inner folds. It varied regularization, SVM kernel/gamma, forest depth/size/leaf size, XGBoost row/column sampling and regularization, and MLP architecture/early stopping. Outer mean AP was 0.9948 for elastic-net LR, 0.9942 for the MLP, 0.9901 for SVM, 0.9895 for XGBoost, 0.9873 for extra trees and 0.9852 for forest. Bigger searches did not deliver a compelling alternative in this budget. Some MLP fits reached 400 iterations; the result is not a claim about all neural networks. [Trial records](runs/diagnostic-v1/diagnostics/search_trials.csv) and the [regularization curve](runs/diagnostic-v1/diagnostics/regularization-curve.png) are development evidence only.

## Locked evaluation and probability interpretation

| Recorded diagnosis | Predicted benign | Predicted malignant |
|---|---:|---:|
| Benign | 71 | 1 |
| Malignant | 2 | 40 |

Accuracy 97.37%; balanced accuracy 96.92%; malignant sensitivity 95.24% (Wilson 95% CI 84.21–98.68%); specificity 98.61% (92.54–99.75%). Precision 97.56%, NPV 97.26%, F1 0.964, F2 0.957, MCC 0.943, kappa 0.943. ROC AUC 0.9950, AP 0.9925, Brier 0.0239, log loss 0.0801. Accuracy summarizes calls at one threshold; AUC/AP summarize rankings. Neither establishes the accuracy of an individual probability.

Cross-fitted sigmoid calibration worsened development Brier from 0.0212 to 0.0272. Isotonic improved Brier slightly (0.0205) but worsened log loss (0.158 vs 0.073): sharp estimates can be penalized heavily when wrong. An eight-equal-width-bin ECE was 0.016 for the reference; empty bins contribute nothing, sparse bins make ECE unstable. The diagnostic logistic calibration regression on OOF logits had intercept 0.025 and slope 1.34; slope one/intercept zero would be ideal. These are internal calibration summaries, not validated absolute patient risks.

## Thresholds, uncertainty and referral

OOF thresholds meeting 95%, 97% and 99% sensitivity targets were 0.5133, 0.4464 and 0.1119. They are design choices, not three independently proven operating points. A 1:1 hypothetical FN:FP cost selected 0.6889, while 10:1 selected 0.0881; the latter is willing to flag more benign cases. Only the prespecified 95% policy was evaluated as the released threshold. It made the same holdout calls as 0.5. Nested development-only threshold ablation also yielded five FN and five FP for each policy overall. Avoid tuning this threshold on the 114 holdout outcomes.

Split-conformal nonconformity is one minus probability assigned to the true class. Use the ceiling of (n+1)×0.90 as a one-based rank on independent calibration scores. Both absent labels and both present labels mean “review.” On holdout, 103/114 true labels were covered (90.35%); average set size 0.921. Nine empty sets and zero two-label sets were referred. Accuracy on 105 automatic cases was 98.10%, with sensitivity 94.87% and specificity 100% **conditional on being automatically classified**. Two automatic errors remained. A referred case has an unknown downstream outcome; do not credit it as a correct call. The coverage claim is marginal under exchangeability, not guaranteed for shifted groups.

## Explainability and error analysis

Worst texture was the strongest reference permutation feature: mean outer-fold AP drop 0.0104, ahead of worst smoothness (0.0048) and worst radius (0.0043). Contrast this with worst perimeter leading the univariate rank analysis: marginal separation and unique information to a fitted model are different questions. In this linear logit model, a centered, scaled value times its coefficient gives the exact independent-background SHAP contribution in log odds. The dashboard displays the largest signed contributions; it does not imply features can be changed independently in tissue.

The [evidence directory](runs/diagnostic-v1/diagnostics) includes waterfall plots for correct B/M, FN/FP and borderline cases; SHAP beeswarm, dependence, global bar, PDP/ICE, coefficient and permutation tables. PDP/ICE can traverse unsupported correlated-feature combinations. The local waterfall explains the refitted development model; the OOF trace describes what a different, fold-trained model did. Do not juxtapose their scores as though the predictions were identical.

Development had five FN and five FP at the fixed threshold. Rows 73 and 135 were malignant, scored 0.088 and 0.112 out of fold, and were missed by all seven designated diverse families at 0.5. Row 13 landed exactly at the learned boundary; a tie is called malignant. The nearest-neighbor trace, feature profiles, shared-error map and projections support case review, **not** relabeling. The strongest failure mode is common error on apparently benign-looking malignant profiles, not just disagreement near 0.5.

![Shared errors in the embeddings](runs/diagnostic-v1/diagnostics/error-locations.png)

## Robustness and limitations

- Same fold-trained reference, same evaluation rows: clean balanced accuracy 0.971; simulated 20% random missingness 0.943; coherent radius/perimeter size perturbation at 20% log-noise scale with quadratic area scaling 0.869. These are synthetic tests on this dataset, not known scanner tolerances. Marginal and shrinkage-Mahalanobis flags can miss plausible-looking shift.
- Mean AP on the learning curve ranged from 0.9928 at 10% of each training fold to 0.9954 at 100%. This does not mean more external data are unnecessary: difficult cases and different acquisition conditions are underrepresented.
- No compatible external cohort identified. No claim of diagnostic utility, regulatory readiness, calibrated screening-population risk, subgroup equity or improved clinical outcomes. See [risk analysis](RISK_ANALYSIS.md). Reusing this holdout for a redesigned release would turn it into development data.

## Conclusion and next study

The interpretable model is a credible **internal benchmark**, not a diagnostic product. Additional transformations and resampling did not provide consistent gains worth the added complexity. Freeze the feature dictionary, extraction algorithms, units, threshold, software hash and referral rule; obtain a consecutive independent multi-site FNA cohort with blinded reference diagnoses. Predefine acceptable uncertainty widths and sample enough malignant cases to estimate sensitivity precisely. Test discrimination, calibration, class-specific referral and subgroup/site effects before considering prospective workflow or outcome studies. Counterfactual biological recommendations and decision-curve claims were intentionally not made without measurement constraints, external prevalence and clinical valuations.

## References

- [UCI Wisconsin Diagnostic dataset, DOI and original publications](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- [Scikit-learn: nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) and [calibration](https://scikit-learn.org/stable/modules/calibration.html).
- Vovk, Gammerman & Shafer, *Algorithmic Learning in a Random World*; [Angelopoulos & Bates, an introduction to conformal prediction](https://arxiv.org/abs/2107.07511).
- [Lundberg & Lee, A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874); Nadeau & Bengio, *Inference for the Generalization Error* (2003).
