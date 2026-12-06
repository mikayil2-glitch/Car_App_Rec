"""Properties any correct weighted-nearest-neighbor recommender must have.

Expected values come from the definition of the method, not from the implementation:
a listing is distance 0 from itself, scaling every weight by the same factor cannot
reorder results, a zero weight makes a feature irrelevant, and with one-hot encoding
every pair of different categories is equally far apart.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from recommender import DEFAULT_WEIGHTS, FEATURES, encode, fit_encoding, recommend

DATA = pd.read_csv(Path(__file__).resolve().parent.parent / 'final_data.csv')
ENC = fit_encoding(DATA)
X = encode(DATA, ENC)

WEIGHT_SETS = {
    'default': DEFAULT_WEIGHTS,
    'all ones': {f: 1.0 for f in FEATURES},
    'price heavy': {**DEFAULT_WEIGHTS, 'Price(USD)': 1.0},
    'only categories': {**{f: 1.0 for f in FEATURES}, 'Mileage': 0.0, 'Year': 0.0, 'Price(USD)': 0.0},
}


def query_for(row_index):
    return encode(DATA.iloc[[row_index]][FEATURES], ENC)[0]


# Bug 1: the original app weighted the listings once with the defaults but the query
# with the slider values, so this failed as soon as any slider moved.
@pytest.mark.parametrize('name', WEIGHT_SETS)
@pytest.mark.parametrize('row', [0, 100, 5000, 14954])
def test_car_queried_with_its_own_specs_is_found_first(name, row):
    _, distances = recommend(X, query_for(row), ENC, WEIGHT_SETS[name])
    assert distances[0] == pytest.approx(0.0)


def test_scaling_all_weights_does_not_change_ranking():
    q = query_for(100)
    idx_a, _ = recommend(X, q, ENC, DEFAULT_WEIGHTS, k=20)
    idx_b, _ = recommend(X, q, ENC, {f: 3 * w for f, w in DEFAULT_WEIGHTS.items()}, k=20)
    assert list(idx_a) == list(idx_b)


def test_zero_weight_makes_feature_irrelevant():
    weights = {**DEFAULT_WEIGHTS, 'Price(USD)': 0.0}
    cheap = DATA.iloc[[100]][FEATURES].assign(**{'Price(USD)': 1_000})
    pricey = DATA.iloc[[100]][FEATURES].assign(**{'Price(USD)': 150_000})
    idx_a, d_a = recommend(X, encode(cheap, ENC)[0], ENC, weights, k=20)
    idx_b, d_b = recommend(X, encode(pricey, ENC)[0], ENC, weights, k=20)
    assert list(idx_a) == list(idx_b)
    np.testing.assert_allclose(d_a, d_b)


# Bug 2: label encoding made categories closer or farther apart by alphabetical order
# (e.g. Gasoline=4 sat next to Hybrid=5 but 4 away from CNG=0).
@pytest.mark.parametrize('col', ['Fuel type', 'Transmission', 'Drivetrain', 'State'])
def test_every_pair_of_different_categories_is_equally_far(col):
    base = DATA.iloc[[0]][FEATURES]
    cats = ENC.categories[col]
    vectors = [encode(base.assign(**{col: c}), ENC)[0] for c in cats]
    weights = {f: 1.0 for f in FEATURES}
    w = np.array([weights[f] for f in ENC.column_feature])
    gaps = {np.sqrt((((a - b) * w) ** 2).sum()).round(12)
            for i, a in enumerate(vectors) for b in vectors[i + 1:]}
    assert gaps == {1.0}, f"{col}: pairwise distances {gaps}"


def test_category_mismatch_costs_its_weight():
    """A different category adds exactly that feature's weight to the distance."""
    row = DATA.iloc[[0]][FEATURES]
    other = next(c for c in ENC.categories['Fuel type'] if c != row['Fuel type'].iloc[0])
    a = encode(row, ENC)[0]
    b = encode(row.assign(**{'Fuel type': other}), ENC)[0]
    _, d = recommend(a.reshape(1, -1), b, ENC, DEFAULT_WEIGHTS, k=1)
    assert d[0] == pytest.approx(DEFAULT_WEIGHTS['Fuel type'])


def test_unknown_category_is_rejected():
    bad = DATA.iloc[[0]][FEATURES].assign(**{'Fuel type': 'Steam'})
    with pytest.raises(ValueError, match='Steam'):
        encode(bad, ENC)
