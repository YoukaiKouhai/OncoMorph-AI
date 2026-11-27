# Data card · Wisconsin Diagnostic study

**Unit of analysis.** A row is an aspirated breast mass with an existing reference diagnosis, not a screening visit or an image. The numbers summarize measurements extracted from digitized fine-needle aspirates; this system does not process mammograms or pathology images. See the [UCI record and citation](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) and [Kaggle distribution](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data). Credit: W. Wolberg, W. Street, O. Mangasarian and collaborators; [dataset DOI](https://doi.org/10.24432/C5DW2B), UCI CC BY 4.0. Dashboard measurements are a development subset; transformations and splits are this project's work.

**Source audit.** 569 records; 357 B (0), 212 M (1). The source contains 33 columns: sample identifier, diagnosis, 30 numeric inputs, and one entirely empty trailing column. No duplicate IDs, complete rows or measurement profiles; no missing, negative, constant or ≥95%-single-valued measurement columns. The original public sample IDs are retained in the source and research trace tables, but never passed to models or displayed in the dashboard. No hospital, scanner, acquisition dates, age, ancestry or demographic fields are available for stratified validation. Unique IDs are not proof of distinct patients or independent collection. The CSV digest and data types are in the manifest and EDA audit.

| Measurement | What the source describes or the name denotes |
|---|---|
| Radius | Distance from a nucleus center to its boundary, averaged over boundary points |
| Texture | Variation in gray-level intensity |
| Perimeter | Length of the traced outline |
| Area | Size enclosed by that outline |
| Smoothness | Local variation in boundary radius |
| Compactness | Boundary length relative to enclosed area |
| Concavity | Extent of inward contour indentations |
| Concave points | Number of concave portions of the contour |
| Symmetry | How symmetric the nuclear shape is |
| Fractal dimension | Coastline-style measure of contour complexity |

Each has a mean, standard error, and worst summary (mean of the three largest measurements). SE is not a per-image standard deviation. Preserve the supplied numerical scale; do not invent physical units. Size, texture and boundary irregularity are plausible discriminating signals. Their association here is descriptive: neither a coefficient nor a ratio proves a biological mechanism. Summary ratios are not measurements of a single nucleus.

**Limits.** Negative values are invalid here; zero concavity can be genuine. No validated clinical reference intervals are available. Tukey fences flag observations for inspection, not removal or claims of physiological impossibility. We retain all rows. These historical sampled masses do not establish population prevalence, representativeness, disease progression, or real-world predictive values.

**External compatibility review.** The [Original Wisconsin dataset](https://archive.ics.uci.edu/dataset/15/breast+cancer+wisconsin+original) uses nine different attributes. The [Prognostic Wisconsin dataset](https://archive.ics.uci.edu/dataset/16/breast+cancer+wisconsin+prognostic) includes similar morphology but follows already-diagnosed invasive cancers for recurrence. Neither validates this benign/malignant decision. A redistributed copy of WDBC is not independent. No compatible independent cohort was supplied or established; this is not an exhaustive registry search.
