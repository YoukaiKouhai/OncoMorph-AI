"""Read either Wisconsin dataset without mixing up their different measurements."""

from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "data.csv"

# Column order matters for the original, headerless file pictured in the slides.
ORIGINAL_FEATURES = (
    "clump_thickness", "uniformity_of_cell_size", "uniformity_of_cell_shape",
    "marginal_adhesion", "single_epithelial_cell_size", "bare_nuclei",
    "bland_chromatin", "normal_nucleoli", "mitoses",
)
MEASUREMENTS = (
    "radius", "texture", "perimeter", "area", "smoothness", "compactness",
    "concavity", "concave points", "symmetry", "fractal_dimension",
)
DIAGNOSTIC_FEATURES = [
    f"{name}_{summary}" for summary in ("mean", "se", "worst") for name in MEASUREMENTS
]


def load_tumors(path=DEFAULT_DATA, dataset="diagnostic"):
    """Return features, binary targets (malignant = 1), and IDs for splitting only."""
    if dataset == "diagnostic":
        frame = pd.read_csv(path, dtype={"id": str})
        features = DIAGNOSTIC_FEATURES
        label_codes = {"B": 0, "M": 1}
    elif dataset == "original":
        frame = pd.read_csv(path, header=None, na_values=["?"], dtype={0: str})
        if frame.shape[1] != 11:
            raise ValueError("Original format needs 11 columns: ID, 9 measurements, class.")
        frame.columns = ["id", *ORIGINAL_FEATURES, "diagnosis"]
        features = list(ORIGINAL_FEATURES)
        label_codes = {2: 0, 4: 1}
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    missing = set(["id", "diagnosis", *features]).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns for {dataset} format: {sorted(missing)}")
    y = frame["diagnosis"].map(label_codes)
    if y.isna().any() or y.nunique() != 2:
        raise ValueError(f"Expected both diagnosis codes {list(label_codes)}, and no others.")
    if frame["id"].isna().any():
        raise ValueError("Sample IDs are required to keep repeated IDs in the same split.")

    # An allowlist excludes the ID, diagnosis, and the CSV's empty trailing column.
    # Keep missing measurements as NaN until we can impute from training data only.
    X = frame[features].apply(pd.to_numeric, errors="raise")
    if np.isinf(X.to_numpy()).any() or X.isna().all().any():
        raise ValueError("Measurements cannot be infinite or entirely missing in a column.")
    return X, y.astype(int), frame["id"]
