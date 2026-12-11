"""Row-level cleaning: duplicates and impossible odometers never reach the results."""
from pathlib import Path

import pandas as pd
import pytest

from listings import MAX_MILEAGE, clean_listings, load_listings

PATH = Path(__file__).resolve().parent.parent / 'final_data.csv'


def row(**kw):
    base = {'Make': 'Honda', 'Model': 'Civic LX', 'Year': 2020, 'Mileage': 30_000, 'Price(USD)': 20_000}
    return base | kw


def test_drops_exact_duplicates_and_impossible_odometers():
    raw = pd.DataFrame([row(), row(), row(Mileage=999_999), row(Mileage=MAX_MILEAGE), row(Price=1)],
                       index=[10, 11, 12, 13, 14])
    cleaned, dropped = clean_listings(raw)
    assert len(cleaned) == 3 and list(cleaned.index) == [0, 1, 2]
    assert list(cleaned['Listing ID']) == [10, 13, 14]  # traceable to the input rows
    assert cleaned['Mileage'].max() == MAX_MILEAGE  # the limit itself is allowed
    assert dropped == {'duplicate listings': 1, f'listings with an odometer over {MAX_MILEAGE:,} miles': 1}


def test_missing_engine_size_column_fails_with_instructions(tmp_path):
    path = tmp_path / 'data.csv'
    pd.read_csv(PATH).drop(columns=['Engine size (L)']).to_csv(path, index=False)
    with pytest.raises(ValueError, match='fix_columns.py'):
        load_listings(path)


def test_real_data():
    cleaned, dropped = load_listings(PATH)
    raw = pd.read_csv(PATH)
    assert len(cleaned) == len(raw) - sum(dropped.values())
    assert not cleaned.drop(columns='Listing ID').duplicated().any() and cleaned['Mileage'].max() <= MAX_MILEAGE
    assert dropped[f'listings with an odometer over {MAX_MILEAGE:,} miles'] == 3  # Sonic 999,999; Prologue; NX 300
