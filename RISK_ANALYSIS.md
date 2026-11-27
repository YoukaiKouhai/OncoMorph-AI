# Research risk register and verification traceability

This is an educational, ISO 14971-inspired hazard analysis, **not** a compliant medical-device risk file, clinical benefit–risk determination or evidence of regulatory clearance. There is no clinical workflow or approved use. Controls below reduce demonstration errors, not patient risk to an established acceptable level.

| Hazard / cause | Hazardous situation → potential harm if misused | Control | Verification | Residual limitation |
|---|---|---|---|---|
| False negative / class overlap | A malignant mass appears benign → delayed assessment | Show FN counts and uncertainty, prohibit clinical use | Locked matrix; error profiles | Two malignant cases missed; singleton errors remain |
| False positive / low threshold | Unnecessary alarm → inappropriate referral | Show specificity, FP counts and illustrative cost trade-off | Boundary and browser tests | Cost ratios not validated |
| Wrong units or corrupted inputs | Misleading score → incorrect inference | Strict 30-field schema, finite nonnegative numbers, range/joint-distance flag | Invalid, missing and extrapolation checks | Plausible but wrong values can pass |
| Missing fields | Implicit substitution → unintended certainty | Reject incomplete UI rows; evaluate internal imputation under stress | Schema and missing-data tests; stress.csv | Real missingness mechanisms unknown |
| Calibration or prevalence shift | Dataset score read as personal risk | Calibrated vs raw comparison; explicit score labeling | Reliability chart, Brier and log loss | Historical class mix only |
| Unsupported populations / distribution shift | Predictions outside intended population → unequal error | Data card, no clinical inference, development envelope | Shift simulation and UI warning | No subgroup fields; OOD detector can miss shift |
| Overreliance | User treats a singleton as assurance | Report unresolved errors and review sets; no treatment suggestions | Holdout selective results and dashboard labels | Warnings are not a human-factors validation |
| Attribution misread as causal | User changes inputs as if they were interventions | Label log odds, correlated features and noncausal edits | Additive coefficient equivalence test | Implausible joint edits remain possible |
| Preprocessing/software failure | Incorrect transformation → inconsistent score | Persist entire pipeline; export mean, scale, coefficients together | Serialization and browser parity tests | Environment drift; no production monitoring |
| Incorrect release or mixing runs | Threshold paired with different model → invalid results | Unique immutable run directory, manifest, explicit build input | Digest, provenance and bundle checks | No signed supply-chain attestation |
| Privacy / executable uploads | Sensitive information disclosed or untrusted model loaded | Static, local CSV processing, no telemetry; no model uploads | Batch schema and browser tests | Do not enter identifiable records |

## Verification matrix

| ID | Requirement | Implementation | Evidence / scope |
|---|---|---|---|
| D01 | Only documented features in canonical order | cohort.validate, tumor_data allowlist | test_schema_and_encoding, test_bad_inputs |
| D02 | Independent development, calibration, evaluation | cohort.cohort, partition log | test_partitions, test_released_provenance |
| M01 | Fold-local fitting/selection; no eval labels in tuning | fitted, outer split, complete pipelines | test_tuning_is_fold_local; review of run_study.py |
| M02 | Cross-fitted calibration/stacking | CalibratedClassifierCV and StackingClassifier with base pipelines | Structural test plus completed outer predictions |
| M03 | Deterministic scores and recoverable artifact | seed, manifest, system.joblib | test_roundtrip_and_determinism |
| P01 | Threshold ties and referral boundaries defined | evaluation.py; browser score | test_threshold_ties, test_conformal_edges |
| P02 | Safe proxy denominator | features.proxies then fold-local imputation | test_zero_division |
| U01 | Same live score as Python; invalid values rejected | dashboard/app.js and JSON export | test_browser_export; browser smoke suite |
| U02 | Readable limitations, no holdout simulator | summary vs development controls | dashboard screenshot; export membership check |
| U03 | Interactive and responsive UI | static HTML, CSS, JS | desktop and 390px Edge tests |

Not verified: independent-site acceptance, usability with clinicians, complete cybersecurity/regulatory lifecycle, prospective calibration or outcomes. For external evaluation, freeze and hash the release and pre-register review criteria before receiving outcomes.
