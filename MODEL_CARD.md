# Model card · diagnostic-v1

**Intended use:** demonstrate model development, explanation and referral trade-offs on public historical morphology summaries. Not for patients, clinical triage, treatment, screening, prognosis, or entering personal information. No FDA clearance, ISO compliance, clinical utility or fairness claim.

**Released classifier:** median imputation, training-set standardization, L2 logistic regression (C=1); 30 inputs. Output is a dataset-conditional score for recorded malignant diagnosis. Check exact versions and CSV digest in [manifest](runs/diagnostic-v1/manifest.json). Load only locally generated trusted joblib files with matching software. The browser uses exported numeric coefficients, not executable pickles. A separately labeled cost-weighted LR is an interactive comparator, not a second validated release.

**Decision policy:** score ≥0.5132501913 gives the binary malignant call (full precision in artifact). Locked on 364 development rows. Prediction sets use 91 separate calibration rows: include benign if p ≤ q, malignant if 1−p ≤ q, q=0.08694. Report singleton sets as likely B/M; refer empty or two-label sets. Adjusting the binary threshold does not recalibrate these sets.

**Evidence:** 114 held-out observations: TN 71, FP 1, FN 2, TP 40. Sensitivity 95.2% (Wilson 95% CI 84.2–98.7%), specificity 98.6% (92.5–99.8%), AP 0.9925, ROC AUC 0.9950, Brier 0.0239. Ninety-percent nominal conformal sets covered 103/114 labels. Of 105 singleton calls, **two were wrong**. Marginal coverage under exchangeability is not conditional coverage for a given patient, subgroup or site.

**Failure modes:** shared errors across diverse classifiers, extrapolation, altered units, mismeasured correlated inputs, prevalence shifts and overconfidence. The rule does not see images or patient context. The experiment has one historical source, no demographic subgroup evaluation and no external validation. Calibration on WDBC cannot be used as an individual's real-world probability of cancer.

**Selection:** sparse LR led the quick development AP ranking; L2 was within the predeclared 0.005 tolerance. The reference has a simple probability model and stable implementation. A smaller measurement panel is promising but not qualified for deployment. See [research report](REPORT.md) for performance variability, negative findings and competing models.
