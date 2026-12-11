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


# ------------------------------------------------------------ display helpers
import pytest  # noqa: E402

import re  # noqa: E402

from controls import (AD_TEXT_MODELS, boosted_weight, display_engine, display_model,  # noqa: E402
                      linked_picks, match_details)


@pytest.mark.parametrize('raw,shown', [
    ('Revuelto NULL', 'Revuelto'), ('Testarossa .', 'Testarossa'),
    ('Huracan Sterrato Sterrato', 'Huracan Sterrato'), ('Veloster N N', 'Veloster N'),
    ('Maybach S S 600', 'Maybach S 600'), ('Camry LE', 'Camry LE'),
    ('Model 3 Long Range', 'Model 3 Long Range'),
    ('AMG C 43 AMG C 43 4MATIC', 'AMG C 43 4MATIC'), ('EQB 300 EQB 300', 'EQB 300'),
    ('ALPINA XB7 ALPINA XB7', 'ALPINA XB7'), ('F-350 F-350 XLT', 'F-350 XLT'),
    ('300M 300M 4 DOOR SEDAN 3.5L V6 HO', '300M 4 DOOR SEDAN 3.5L V6 HO'),
    ('NULL', 'NULL'),
    ('Q70 2015 INFINITI Q70 V6 4D SEDAN GREAT-DEAL 615-730-9991', 'Q70'),
])
def test_display_model(raw, shown):
    assert display_model(raw) == shown


AD_MARKERS = re.compile(r'[!*$]|\d{3}-\d{3}-\d{4}|\b(RARE|DEAL|MILES|LOADED|MSRP|BUY IT NOW)\b')


def test_ad_text_overrides_match_real_listings():
    # A stale key (model renamed or removed from the data) would silently do nothing.
    assert set(AD_TEXT_MODELS) <= set(DATA['Model'])


def test_no_listing_shows_dealer_ad_text():
    shown = {display_model(m) for m in DATA['Model'].unique()}
    leaking = sorted(m for m in shown if AD_MARKERS.search(m))
    assert leaking == []


def test_display_engine():
    assert display_engine('4-Cylinder', 2.5) == '4-Cylinder, 2.5 L'
    assert display_engine('8-Cylinder', 5.0) == '8-Cylinder, 5.0 L'
    assert display_engine('Electric', float('nan')) == 'Electric'
    assert display_engine('Unknown', None) == 'Unknown'


TARGET = {'State': 'used', 'Drivetrain': 'AWD', 'Fuel type': 'Gasoline', 'Transmission': 'Automatic',
          'Engine': '4-Cylinder', 'Mileage': 20_000, 'Year': 2020, 'Price(USD)': 30_000}
CAR = {'State': 'certified', 'Drivetrain': 'AWD', 'Fuel type': 'Gasoline', 'Transmission': 'Manual',
       'Engine': '4-Cylinder', 'Mileage': 26_500, 'Year': 2019, 'Price(USD)': 28_750}


def test_match_details_lists_only_weighted_features_most_important_first():
    weights = {'Price(USD)': 0.5, 'Mileage': 0.1, 'Year': 0.2, 'Drivetrain': 0.3, 'Transmission': 0.05,
               'State': 0.0, 'Fuel type': 0.0, 'Engine': 0.0}
    assert match_details(TARGET, CAR, weights) == [
        'Price: $1,250 under your $30,000 target',
        '✅ Drivetrain: AWD',
        'Model year: 2019, 1 year older than your 2020 target',
        'Odometer: 6,500 miles more than your 20,000-mile target',
        '❌ Gearbox: Manual (you picked Automatic)',
    ]


def test_match_details_exact_hits_and_condition_names():
    weights = dict.fromkeys(TARGET, 0.0) | {'Price(USD)': 1.0, 'Year': 0.9, 'Mileage': 0.8, 'State': 0.7}
    car = TARGET | {'State': 'certified'}
    assert match_details(TARGET, car, weights) == [
        'Price: right on your $30,000 target',
        'Model year: 2020, same as your target',
        'Odometer: right on your 20,000-mile target',
        '❌ Condition: Certified pre-owned (you picked Used)',
    ]
    assert match_details(TARGET, car, dict.fromkeys(TARGET, 0.0)) == []


COMMON = {'Fuel type': 'Gasoline', 'Engine': '4-Cylinder'}


@pytest.mark.parametrize('changed,picks,expected', [
    ('Fuel type', {'Fuel type': 'Electric', 'Engine': '4-Cylinder'}, {'Engine': 'Electric'}),
    ('Fuel type', {'Fuel type': 'Hybrid', 'Engine': 'Electric'}, {'Engine': '4-Cylinder'}),
    ('Fuel type', {'Fuel type': 'Diesel', 'Engine': '6-Cylinder'}, {}),
    ('Engine', {'Fuel type': 'Gasoline', 'Engine': 'Electric'}, {'Fuel type': 'Electric'}),
    ('Engine', {'Fuel type': 'Electric', 'Engine': '8-Cylinder'}, {'Fuel type': 'Gasoline'}),
    ('Engine', {'Fuel type': 'Hybrid', 'Engine': '4-Cylinder'}, {}),
])
def test_linked_picks(changed, picks, expected):
    assert linked_picks(changed, picks, COMMON) == expected


def test_boosted_weight_raises_but_never_lowers():
    assert boosted_weight(0.0) == 0.5
    assert boosted_weight(0.13) == 0.5
    assert boosted_weight(0.8) == 0.8


def test_fit_picks_leaves_every_vibe_preset_unchanged_on_the_full_inventory():
    """The fix for small datasets must not move any preset on the real data."""
    from controls import fit_picks
    from listings import load_listings
    from recommender import fit_encoding
    from vibes import ANY, VIBES, preset_values
    data, _ = load_listings(Path(__file__).resolve().parent.parent / 'final_data.csv')
    categories = fit_encoding(data).categories
    common = {col: data[col].mode()[0] for col in categories}
    years = (int(data['Year'].min()), int(data['Year'].max()))
    stops = price_options(data['Price(USD)'].max())
    for key in [ANY] + [v.key for v in VIBES]:
        picks, _ = preset_values(key, common)
        assert fit_picks(picks, years, stops, categories, common) == picks, key


def test_fit_picks_clamps_year_snaps_price_and_replaces_missing_categories():
    from controls import fit_picks
    picks = {'Year': 2020, 'Price(USD)': 1_000_000, 'Fuel type': 'Hybrid', 'Drivetrain': 'FWD', 'Mileage': 5_000}
    fitted = fit_picks(picks, years=(2022, 2024), prices=[0, 20_000, 50_000],
                       categories={'Fuel type': ['Gasoline'], 'Drivetrain': ['AWD', 'FWD']},
                       common={'Fuel type': 'Gasoline', 'Drivetrain': 'AWD'})
    assert fitted == {'Year': 2022, 'Price(USD)': 50_000, 'Fuel type': 'Gasoline', 'Drivetrain': 'FWD',
                      'Mileage': 5_000}
    assert fit_picks({'Year': 2030}, (2022, 2024), [0], {}, {})['Year'] == 2024
    assert picks['Year'] == 2020  # the caller's dict is not modified
