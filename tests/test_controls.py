from pathlib import Path

import pandas as pd

from controls import price_options

DATA = pd.read_csv(Path(__file__).resolve().parent.parent / 'final_data.csv')


def test_every_listing_price_is_reachable():
    # The old slider stopped at $200,000, hiding 144 listings (max $3,999,900).
    stops = price_options(DATA['Price(USD)'].max())
    assert stops[-1] >= DATA['Price(USD)'].max()


def test_tiers_are_fine_where_most_cars_are():
    stops = price_options(4_000_000)
    assert stops[:3] == [0, 1_000, 2_000]
    assert 20_000 in stops and 34_000 in stops  # default and median price
    assert stops[stops.index(100_000) + 1] == 110_000
    assert stops[stops.index(500_000) + 1] == 600_000


def test_stops_strictly_increase_and_stop_at_first_covering_value():
    stops = price_options(3_999_900)
    assert all(a < b for a, b in zip(stops, stops[1:]))
    assert stops[-1] == 4_000_000
    assert price_options(450_000)[-1] == 500_000


from controls import HELP, LABELS, WEIGHT_HELP, WEIGHT_LABELS, display_value
from recommender import FEATURES


def test_every_feature_has_label_and_tooltips():
    for f in FEATURES:
        assert LABELS[f] and HELP[f] and WEIGHT_HELP[f] and WEIGHT_LABELS[f]


def test_condition_is_not_described_as_location():
    # The original app labelled this column "the car's location"; it is new/used/certified.
    assert LABELS['State'] == 'Condition'
    for text in (HELP['State'], WEIGHT_HELP['State']):
        assert 'location' not in text.lower()
    assert sorted(DATA['State'].unique()) == ['certified', 'new', 'used']
    assert display_value('State', 'certified') == 'Certified pre-owned'


def test_price_help_says_target_not_maximum():
    assert 'target' in HELP['Price(USD)'] and 'not a hard maximum' in HELP['Price(USD)']
