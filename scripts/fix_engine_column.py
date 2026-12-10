"""Rebuild final_data.csv's Engine column from the raw engine text, and add 'Engine size (L)'.

    python scripts/fix_engine_column.py

The raw text is in pre_cleaned_data.csv, which has the same rows in the same order as
final_data.csv. The script checks that alignment (condition, mileage, price, year, make
and model must match on every row) and stops without writing if it doesn't hold.
Parsing rules and the reason for this fix are in engine.py. Safe to run more than once.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from engine import parse_engine  # noqa: E402

FINAL = ROOT / 'final_data.csv'
RAW = ROOT / 'pre_cleaned_data.csv'
ALIGN_ON = ['State', 'Mileage', 'Price(USD)', 'Year', 'Make', 'Model']
SIZE = 'Engine size (L)'


def main():
    final = pd.read_csv(FINAL)
    raw = pd.read_csv(RAW, low_memory=False)
    if len(final) != len(raw):
        sys.exit(f'Row counts differ: {len(final)} vs {len(raw)}; not writing.')
    for col in ALIGN_ON:
        mismatched = (final[col].astype(str).to_numpy() != raw[col].astype(str).to_numpy()).sum()
        if mismatched:
            sys.exit(f'{mismatched} rows differ in {col!r}; files are not aligned; not writing.')

    before = final['Engine'].value_counts()
    parsed = pd.Series([parse_engine(text, fuel) for text, fuel in zip(raw['Engine'], final['Fuel type'])],
                       index=final.index)
    final['Engine'] = parsed.str[0]
    sizes = parsed.str[1].astype(float)
    if SIZE in final.columns:
        final[SIZE] = sizes
    else:
        final.insert(final.columns.get_loc('Engine') + 1, SIZE, sizes)
    final.to_csv(FINAL, index=False)

    print('Engine before:', before.to_dict())
    print('Engine after: ', final['Engine'].value_counts().to_dict())
    print(f'{SIZE} known for {sizes.notna().mean():.1%} of listings')


if __name__ == '__main__':
    main()
