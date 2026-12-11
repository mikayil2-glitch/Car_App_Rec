"""Load the listings and drop rows that can't be right, so they never reach the results.

Rules (each one is a data error, not a preference):
- Exact duplicate rows: the same listing scraped twice. Without this the top 5 can show
  the same car twice.
- Odometer above MAX_MILEAGE: placeholders and typos (a 999,999-mile Sonic, a *new*
  2024 Prologue at 656,000 miles, a 2019 Lexus at 791,378). They also stretch the
  mileage scale that every distance is measured on.
"""
import pandas as pd

MAX_MILEAGE = 500_000


ID = 'Listing ID'


def clean_listings(raw: pd.DataFrame):
    """(cleaned DataFrame with a fresh 0..n-1 index, dict of how many rows each rule dropped).

    Each kept row gets a 'Listing ID': its row label in the input (for final_data.csv, the
    0-based data row), so a result can be traced back to the file.
    """
    duplicate = raw.duplicated()
    bad_mileage = ~duplicate & (raw['Mileage'] > MAX_MILEAGE)
    dropped = {'duplicate listings': int(duplicate.sum()),
               f'listings with an odometer over {MAX_MILEAGE:,} miles': int(bad_mileage.sum())}
    kept = raw[~duplicate & ~bad_mileage]
    return kept.assign(**{ID: kept.index}).reset_index(drop=True), dropped


REQUIRED = ['State', 'Mileage', 'Price(USD)', 'Year', 'Make', 'Model', 'Exterior color', 'Drivetrain',
            'Fuel type', 'Transmission', 'Engine', 'Engine size (L)']


def load_listings(path):
    raw = pd.read_csv(path)
    missing = [col for col in REQUIRED if col not in raw.columns]
    if missing:
        hint = (" Run `python scripts/fix_columns.py` (needed after regenerating the data "
                "with CleanDatasetForML.ipynb)." if 'Engine size (L)' in missing else "")
        raise ValueError(f"{path} is missing column(s) {missing}.{hint}")
    return clean_listings(raw)
