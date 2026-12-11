"""Eligibility, ranking signals and facts shown on each card, from hand-built rows."""
import pandas as pd

from shortlist import (NEW_MILEAGE_FLAG, condition_check, differences, driven_new, eligibility_note, eligible,
                       key_facts, rank_signals)
from vibes import VIBES_BY_KEY


def car(**kw):
    base = {'State': 'used', 'Mileage': 10_313, 'Price(USD)': 22_444, 'Year': 2021, 'Make': 'Volkswagen',
            'Model': 'Tiguan 2.0T S 4MOTION', 'Drivetrain': 'AWD', 'Fuel type': 'Gasoline',
            'Transmission': 'Automatic', 'Engine': '4-Cylinder', 'Engine size (L)': 2.0}
    return pd.Series(base | kw)


PRICES = pd.Series([22_444, 22_445, 9_000, float('nan')])


def test_price_at_the_limit_is_eligible_and_one_dollar_over_is_not():
    mask, steps = eligible(PRICES, max_price=22_444)
    assert mask.tolist() == [True, False, True, False]  # no price -> can't be confirmed
    assert steps == [('listings', 4), ('are at or under $22,444', 2)]
    mask, _ = eligible(PRICES, max_price=22_443)
    assert mask.tolist() == [False, False, True, False]


def test_vibe_and_limit_combine_and_are_counted_in_order():
    mask, steps = eligible(PRICES, vibe_mask=[True, True, False, True], vibe_name='Daily Driver',
                           max_price=30_000)
    assert mask.tolist() == [True, True, False, False]
    assert steps == [('listings', 4), ('match Daily Driver', 3), ('are at or under $30,000', 2)]


def test_no_rules_keeps_everything():
    mask, steps = eligible(PRICES)
    assert mask.all() and steps == [('listings', 4)]


def test_eligibility_note_from_the_brief():
    # $25,000 ceiling, $22,444 Tiguan -> $2,556 below.
    assert eligibility_note(car(), max_price=25_000) == '$2,556 below your $25,000 limit'
    assert eligibility_note(car(), max_price=22_444) == 'at your $22,444 limit'
    assert eligibility_note(car(), vibe=VIBES_BY_KEY['daily']) == '☕ Daily Driver'
    assert eligibility_note(car()) == ''


def test_key_facts_keep_their_order_and_say_when_missing():
    assert key_facts(car()) == ['10,313 mi', 'AWD', 'Automatic']
    assert key_facts(car(Drivetrain='Unknown', Transmission='Unknown')) == [
        '10,313 mi', 'Drivetrain not listed', 'Gearbox not listed']


TARGET = {'State': 'used', 'Drivetrain': 'AWD', 'Fuel type': 'Gasoline', 'Transmission': 'Automatic',
          'Engine': '4-Cylinder', 'Mileage': 10_000, 'Year': 2020, 'Price(USD)': 20_000}


def test_rank_signals_name_only_weighted_features_heaviest_first():
    weights = {'Price(USD)': 0.2, 'State': 0.15, 'Drivetrain': 0.13, 'Transmission': 0.0,
               'Fuel type': 0.0, 'Engine': 0.0, 'Mileage': 0.0, 'Year': 0.0}
    assert rank_signals(TARGET, car(), weights) == [
        ('near', '$2,444 over your $20,000 price target'), ('match', 'Used'), ('match', 'AWD')]


def test_unknown_value_is_unverified_not_a_match_or_miss():
    weights = {f: 0.0 for f in TARGET} | {'Transmission': 0.5}
    assert rank_signals(TARGET, car(Transmission='Unknown'), weights) == [('unverified', 'gearbox not listed')]
    assert rank_signals(TARGET, car(Transmission='Manual'), weights) == [('miss', 'Manual, not Automatic')]


def test_differences_from_the_reference_screen():
    # Brief's reference pair: Tiguan $22,444 vs Encore $23,752 (both rows from final_data.csv).
    encore = car(Make='Buick', Model='Encore Preferred', Mileage=13_276, **{'Price(USD)': 23_752},
                 **{'Engine size (L)': 1.4})
    assert differences(car(), encore) == ['$1,308 more', '2,963 more miles',
                                          '4-Cylinder, 1.4 L vs 4-Cylinder, 2.0 L']
    assert differences(car(), car()) == []


def test_unknown_values_are_not_reported_as_differences():
    unknown = car(Drivetrain='Unknown', Transmission='Unknown', Engine='Unknown', **{'Engine size (L)': float('nan')})
    assert differences(car(), unknown) == ['drivetrain not listed', 'gearbox not listed', 'engine not listed']
    assert differences(unknown, car()) == ['AWD (drivetrain not listed on #1)', 'Automatic (gearbox not listed on #1)',
                                           '4-Cylinder, 2.0 L (engine not listed on #1)']


def test_new_listing_is_flagged_only_past_1000_miles():
    assert NEW_MILEAGE_FLAG == 1000
    assert not driven_new(car(State='new', Mileage=1_000)) and condition_check(car(State='new', Mileage=1_000)) is None
    assert driven_new(car(State='new', Mileage=1_001))
    assert condition_check(car(State='new', Mileage=7_867)) == (
        "Listed as new with 7,867 mi; most new listings show under 100. Possibly a demo or loaner: "
        "ask whether it was ever titled and when the warranty started.")


def test_used_and_certified_cars_are_never_flagged_for_mileage():
    assert not driven_new(car(State='used', Mileage=36_646))
    assert not driven_new(car(State='certified', Mileage=36_646))
    assert not driven_new(car(State='new', Mileage=float('nan')))  # unknown odometer: nothing to claim


def test_condition_match_on_a_driven_new_car_says_it_is_as_listed():
    target = {'State': 'new'}
    assert rank_signals(target, car(State='new', Mileage=7_867), {'State': 0.5}) == [('match', 'New, as listed')]
    assert rank_signals(target, car(State='new', Mileage=6), {'State': 0.5}) == [('match', 'New')]
    # Ranking is untouched: a driven new car still matches "new" and still misses "used".
    assert rank_signals({'State': 'used'}, car(State='new', Mileage=7_867), {'State': 0.5}) == [
        ('miss', 'New, not Used')]
