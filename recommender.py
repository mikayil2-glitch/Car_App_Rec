"""Ranking logic for the car recommender, kept free of Streamlit so it can be tested.

How a car becomes a vector:
- Numeric features (Mileage, Year, Price) are standardized: 1 unit = 1 standard deviation.
- Each categorical feature is one-hot encoded: one column per category. The active
  column holds 1/sqrt(2), so any two *different* categories are exactly 1 unit apart
  (two columns differ by 1/sqrt(2) each -> sqrt(1/2 + 1/2) = 1). That puts a category
  mismatch on the same scale as a 1-standard-deviation numeric difference, and makes
  every pair of categories equally far apart (no fake ordering).

How distance works:
- Every column is multiplied by the weight of the feature it belongs to, on BOTH the
  listings and the query, at query time. Weighted Euclidean distance is then
  sqrt(sum over features of (weight * difference)^2).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

CATEGORICAL = ['State', 'Drivetrain', 'Fuel type', 'Transmission', 'Engine']
NUMERIC = ['Mileage', 'Year', 'Price(USD)']
FEATURES = CATEGORICAL + NUMERIC

DEFAULT_WEIGHTS = {
    'Fuel type': 0.13,
    'Engine': 0.13,
    'Transmission': 0.13,
    'Drivetrain': 0.13,
    'Mileage': 0.065,
    'Year': 0.065,
    'Price(USD)': 0.2,
    'State': 0.15,
}

_ONE_HOT_VALUE = 1 / np.sqrt(2)


@dataclass
class Encoding:
    """What is learned from the listings: the scaler and each feature's categories."""
    scaler: StandardScaler
    categories: dict  # feature name -> sorted list of category strings
    column_feature: list  # for each encoded column, the feature it belongs to


def fit_encoding(data: pd.DataFrame) -> Encoding:
    scaler = StandardScaler().fit(data[NUMERIC])
    categories = {col: sorted(data[col].astype(str).unique()) for col in CATEGORICAL}
    column_feature = list(NUMERIC)
    for col in CATEGORICAL:
        column_feature += [col] * len(categories[col])
    return Encoding(scaler, categories, column_feature)


def encode(rows: pd.DataFrame, enc: Encoding) -> np.ndarray:
    """Turn rows with the FEATURES columns into the numeric matrix used for distance."""
    parts = [enc.scaler.transform(rows[NUMERIC])]
    for col in CATEGORICAL:
        values = rows[col].astype(str).to_numpy()
        unknown = set(values) - set(enc.categories[col])
        if unknown:
            raise ValueError(f"Unknown {col} value(s): {sorted(unknown)}")
        one_hot = (values[:, None] == np.array(enc.categories[col])[None, :])
        parts.append(one_hot * _ONE_HOT_VALUE)
    return np.hstack(parts).astype(float)


def column_weights(enc: Encoding, weights: dict) -> np.ndarray:
    missing = set(FEATURES) - set(weights)
    if missing:
        raise ValueError(f"Missing weight(s) for: {sorted(missing)}")
    return np.array([weights[f] for f in enc.column_feature], dtype=float)


def recommend(X: np.ndarray, query: np.ndarray, enc: Encoding, weights: dict, k: int = 5,
              candidates=None):
    """Return (row indices, distances) of the k listings closest to `query`, nearest first.

    `candidates` is an optional boolean mask over the rows of X; only those rows can be
    returned. Fewer than k results come back when fewer than k rows are candidates.
    """
    w = column_weights(enc, weights)
    pool = np.arange(len(X)) if candidates is None else np.flatnonzero(np.asarray(candidates, dtype=bool))
    if candidates is not None and len(candidates) != len(X):
        raise ValueError(f"candidates has {len(candidates)} entries for {len(X)} listings")
    diff = (X[pool] - query.reshape(1, -1)) * w
    distances = np.sqrt((diff ** 2).sum(axis=1))
    order = np.argsort(distances, kind='stable')[:k]
    return pool[order], distances[order]
