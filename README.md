# OncoMorph-AI · Morphology Lab

An explainable classification and selective-referral study on the Wisconsin Diagnostic breast-mass dataset. **Research and education only; not medical advice, a medical device or an estimate of personal cancer risk.**

**Start here:** [scientific report](REPORT.md) · [pre-fit plan](PROJECT_PLAN.md) · [model card](MODEL_CARD.md) · [data card](DATA_CARD.md) · [risk and verification matrix](RISK_ANALYSIS.md) · [full leaderboard](runs/diagnostic-v1/leaderboard.csv).

![Local dashboard](dashboard-preview.png)

## Results worth examining

| Question | Measured result |
|---|---|
| Is a linear model competitive? | Standard L2 mean development AP 0.9954 versus 0.9976 for the best primary sparse-selection model and 0.9952 for stacking. |
| How often was malignancy missed? | 2/42 malignant holdout cases missed; one of 72 benign cases flagged. Sensitivity 95.2%, but its 95% interval extends down to 84.2%. |
| Do the strongest marginal and fitted-model signals coincide? | Worst perimeter led marginal separation, while permuting worst texture caused the largest average AP drop in the reference. |
| Does referral resolve the errors? | Nine of 114 cases referred; two of the remaining 105 singleton decisions were wrong. |
| Does the system tolerate perturbations? | Mean development balanced accuracy fell from 0.971 to 0.869 under the strongest simulated correlated size shifts. |

## How the pieces fit

```text
data/data.csv → allowlisted tumor_data.py loader → cohort.py
                          ├─ 364 development → nested comparisons → OOF scores → threshold
                          │                  → label-free PCA / UMAP; statistics; error analysis
                          ├─  91 calibration → frozen model → conformal quantile
                          └─ 114 holdout     → frozen system → one evaluation summary
development examples + portable linear coefficients + aggregate holdout counts
                          └─ static dashboard in site/
```

This repository is self-contained. The separate course draft is not required. The nine-feature Wisconsin Original dataset is distinct from the 30-feature Diagnostic dataset used here.

## Open the built application (no training or installation required)

Double-click [site/offline.html](site/offline.html) to explore locally without a server. Keep it beside the generated assets. To serve the normal, smaller index page instead:

From the repository root:

```powershell
python -m http.server 8765 --bind 127.0.0.1 --directory site
```

Open [the local dashboard](http://127.0.0.1:8765/). There is no external prediction API, telemetry, or patient-data upload. Use HTTP for `index.html` because it loads a JSON asset; `offline.html` embeds the same data and can be opened directly.

Compare 44 configurations on development predictions, adjust threshold and hypothetical error cost, inspect singleton vs referral outcomes, inspect example errors, change measurements, or score a public example CSV locally. Live scoring exposes the frozen reference and one cost-weighted linear comparator; the other benchmarks are available for OOF comparison, not as live serialized services. Explanations are additive log odds, not treatment suggestions.

## Reproduce on Windows

Tested on CPython 3.13.14. Clone the repository and run the commands from its root. The bundled data are already in `data/`.

```powershell
python -m venv .repro
$py = ".\.repro\Scripts\python.exe"
& $py -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMBA_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
& $py run_study.py --mode quick --name reproduction
& $py run_study.py --mode research --development-only --name repeated-reproduction
& $py explore.py reproduction
& $py diagnostics.py reproduction
& $py compare.py reproduction repeated-reproduction
& $py optimization.py reproduction
& $py error_atlas.py reproduction
& $py build_dashboard.py reproduction --destination site-reproduction
```

On macOS/Linux, use `.repro/bin/python` and set those environment variables with `export`. Choose **new run names**: the experiment runner refuses to replace an existing run. The initial UMAP/Numba import can take time. Randomness is fixed; minor floating-point, timing or tie-breaking differences can occur across platforms or library versions. Only reproduce the primary holdout analysis to verify implementation, never to choose a different model. Development-only mode never predicts the holdout.

## Code and artifacts

| File | Responsibility |
|---|---|
| settings.json, cohort.py, features.py | Protocol, schema, disjoint cohorts and morphology proxies |
| candidates.py, run_study.py | Model registry, preprocessing, bounded grid search, nested evaluation, release and local tracking |
| evaluation.py, compare.py, optimization.py | Metrics, paired comparisons, operating policies, ablations and bounded randomized searches |
| explore.py | Audit and development-only statistical analysis, PCA, UMAP, feature distributions |
| diagnostics.py, error_atlas.py | Calibration, selective risk, SHAP, error profiles, stress/learning curves and portable score data |
| dashboard/, build_dashboard.py, site/ | Maintained web source, static exporter and ready-to-serve result |
| test_study.py, test_browser.py | Unit, model/artifact integration and browser checks |

The [primary run](runs/diagnostic-v1/) stores the model bundle, settings/digest, partitions, fold scores, parameters, OOF predictions, timings and [final metrics](runs/diagnostic-v1/final.json). The [repeated study](runs/repeated-dev/) deliberately has no holdout evaluation. [Diagnostic outputs](runs/diagnostic-v1/diagnostics/) include cost curves, refitted-vs-OOF explanations, confidence/coverage, labeled error locations, feature importance and perturbation tables. The PDF-like scientific figures are lossless PNGs; the CSVs retain the underlying numbers. Versioned directories are the experiment tracker; no hosted service is needed.

![Validation panels](runs/diagnostic-v1/diagnostics/validation.png)

## Verify

```powershell
& $py -m unittest -v test_study
# With the bundled site served locally and Microsoft Edge installed:
& $py test_browser.py http://127.0.0.1:8765/
```

Artifact integration tests target the bundled, named diagnostic-v1 release. For an independent reproduction, compare the two manifests, split memberships and CSV metrics. Do not load joblib artifacts from untrusted sources. Browser export tests compare the linear probabilities with scikit-learn on every development case.

## Scope

The data come from a single historical diagnostic source. No external cohort, patient-outcome trial, validated costs or demographic subgroup evaluation was available. The report distinguishes actual holdout results from exploration. More search trials, synthetic patients, or a more elaborate dashboard do not replace independent validation. See the [UCI dataset and references](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

## License

Project code is [MIT licensed](LICENSE). The Wisconsin Diagnostic dataset and its redistributed data are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [data attribution](data/README.md).
