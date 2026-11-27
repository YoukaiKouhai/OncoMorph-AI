# Research protocol • version 2

## Inventory and boundaries

The study began with a course prototype, a Wisconsin Diagnostic CSV, and no completed experiments or trained artifacts. This repository packages the research edition with its own loader, data, reproducible experiment scripts, tracked release artifacts, and offline dashboard. Establish standardized L2 logistic regression as reference, and class-prior prediction as a sanity check. The nine-feature Wisconsin Original format is a different task input, not external validation.

## Protocol fixed before fitting
- Use seed 133 and a stratified 20% holdout. Split the other 80% stratified 80:20 into development and independent conformal calibration. Stop if IDs or measurement rows repeat rather than silently violate independence. Count and audit all rows, but conduct label-informed EDA on development only.
- Develop every model family on identical outer folds. Tune only in inner folds by average precision. Quick: 3 outer × 2 inner; research: repeated 5-fold twice × 3 inner. Keep grids deliberately small. Fold variability is descriptive, not independent replication.
- Rank by mean outer average precision. Within 0.005 of the leader prefer the standard L2 reference if eligible, otherwise choose the leader. This tolerance favors interpretability and is not a significance test. Family selection is itself adaptive; reserve the untouched final holdout for the chosen system. Inspect calibration, sensitivity and error counts rather than implying AP captures all trade-offs.
- Use development out-of-fold probabilities to select the highest-specificity threshold attaining 95% malignant sensitivity (ties favor higher sensitivity then higher threshold). This is a design target, not a promised test sensitivity. Use a disjoint split-conformal partition to select the 90% marginal coverage quantile. No refit after calibration. Evaluate the frozen model and fixed baseline once on holdout, include paired uncertainty.
- Do not use holdout results to redesign experiments. Research-mode reruns on the same file are not fresh independent studies.

## Architecture, phases and deliverables
1. Data schema, audit, EDA, biomedical proxies, source and limitations card.
2. sklearn pipelines and bounded nested benchmark; fold metrics, OOF predictions, selection and ablations.
3. Decision rules, calibration, conformal sets, uncertainty, paired comparisons and error profiles.
4. Robustness, feature explanations, figures, serialized artifacts and scientific report.
5. Local interactive research dashboard, static portfolio integration, tests, risk register and verification matrix.

## Risks / acceptance checks
Small single-source data, redundant morphology summaries, unknown acquisition variability, absent demographic strata, sensitivity estimated from few positives, workload of larger searches. No clinical use, no invented results. Verify disjoint partitions, fit/transform isolation, target exclusion, decision thresholds, serialization round trip, invalid input, and real UI responses.

## Progress
- [x] Inventory, CSV header/counts, protocol and reference choice.
- [x] Measured primary experiment: 132 model/fold evaluations; selected reference retained before holdout.
- [x] Development-only replication: 460 model/fold evaluations; no new holdout decision.
- [x] Audit, morphology statistics, PCA/UMAP, EDA figures, calibrated comparators, stress tests, explanation, objective/threshold comparisons and error atlas.
- [x] Stored model, portable export, two versioned result directories, and scientific report/cards.
- [x] Supplementary six-family randomized search (108 recorded trial/fold combinations), alternative objectives and reference regularization curve. Development only; no release changes.
- [x] Local dashboard, static portfolio entry, ten automated unit/integration tests and desktop/mobile browser checks.

## Completion record and budget

The primary outer fits including inner tuning took about 25 aggregate fit-seconds; repeated development fits about 108 (excludes imports, prediction, EDA and diagnostics). Actual times by fold are recorded. Explicit compact grids and separate objective sensitivity experiments replace a broad stochastic search. A single modest MLP was tested rather than fitting a deeper network. t-SNE and biological counterfactual recommendations were not used: PCA/UMAP already provide complementary views and physically plausible interventions are undefined. No clinical decision-curve utility claim was made. External validation, prospectively costed referral policies, and instrument-specific perturbation models remain open research tasks, not passed deliverables.
