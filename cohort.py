"""Shared schema and frozen study partitions. All arrays use the CSV row index."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from tumor_data import DIAGNOSTIC_FEATURES as FEATURES, load_tumors

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "data.csv"

def validate(frame: pd.DataFrame, *, allow_missing=False) -> pd.DataFrame:
    """Require exactly the documented measurements; reject identifiers and nonnumeric inputs."""
    if set(frame.columns) != set(FEATURES) or not frame.columns.is_unique or not len(frame):
        raise ValueError("Provide exactly the 30 named morphology measurements and at least one row.")
    X = frame[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    if np.isinf(X).any().any() or (X < 0).any().any() or (not allow_missing and X.isna().any().any()):
        raise ValueError("Expected finite, nonnegative measurements without missing fields.")
    return X

def cohort(seed: int):
    X, y, ids = load_tumors(CSV)
    X = validate(X, allow_missing=True)
    if ids.duplicated().any() or X.duplicated().any():
        raise ValueError("Repeated ID or measurement vector: revise grouping before evaluation.")
    remaining, test = train_test_split(X.index, test_size=.2, stratify=y, random_state=seed)
    dev, cal = train_test_split(remaining, test_size=.2, stratify=y.loc[remaining], random_state=seed)
    return X, y, ids, np.asarray(dev), np.asarray(cal), np.asarray(test)
