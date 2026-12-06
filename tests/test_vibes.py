"""Vibe tagging on hand-written listings (expected tags decided by car knowledge, not by the code),
plus checks that each preset is internally consistent and that vibe filtering works."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from controls import price_options
from recommender import FEATURES, NUMERIC, encode, fit_encoding, recommend
from vibes import VIBES, VIBES_BY_KEY, displacement_litres, tag_listings

DATA = pd.read_csv(Path(__file__).resolve().parent.parent / 'final_data.csv')


def car(make, model, year=2020, price=40_000, miles=20_000, drivetrain='AWD', fuel='Gasoline',
        transmission='Automatic', engine='V6', color='Black', state='used'):
    return {'Make': make, 'Model': model, 'Year': year, 'Price(USD)': price, 'Mileage': miles,
            'Drivetrain': drivetrain, 'Fuel type': fuel, 'Transmission': transmission, 'Engine': engine,
            'Exterior color': color, 'State': state}


def tags_of(**kw):
    return {k for k, v in tag_listings(pd.DataFrame([car(**kw)])).iloc[0].items() if v}


# (car, vibe, should it carry the tag?)
CASES = [
    # Sport: real driver's cars
    (dict(make='Mazda', model='MX-5 Miata Club', drivetrain='RWD'), 'sport', True),
    (dict(make='Ford', model='Mustang GT Premium', drivetrain='RWD'), 'sport', True),
    (dict(make='Honda', model='Civic Type R'), 'sport', True),
    (dict(make='Honda', model='Civic Si Base'), 'sport', True),
    (dict(make='BMW', model='M3 Competition'), 'sport', True),
    (dict(make='Volkswagen', model='Golf GTI S'), 'sport', True),
    (dict(make='Ford', model='Focus ST'), 'sport', True),
    # Sport: false positives that look sporty by name only
    (dict(make='Kia', model='Sportage LX'), 'sport', False),
    (dict(make='Kia', model='Forte GT-Line'), 'sport', False),
    (dict(make='Dodge', model='Journey GT'), 'sport', False),
    (dict(make='Ram', model='1500 ST'), 'sport', False),
    (dict(make='Ford', model='Edge ST Line'), 'sport', False),
    (dict(make='Mazda', model='CX-90 3.3 Turbo S Premium'), 'sport', False),
    (dict(make='Mitsubishi', model='Outlander Sport 2.0 ES'), 'sport', False),
    (dict(make='BMW', model='330i M Sport'), 'sport', False),
    (dict(make='Lexus', model='RX 350 F Sport'), 'sport', False),
    (dict(make='Volkswagen', model='Atlas 2.0T SEL R-Line'), 'sport', False),
    (dict(make='Hyundai', model='Kona N Line S'), 'sport', False),
    (dict(make='Mercedes-Benz', model='C 300 AMG Line'), 'sport', False),
    (dict(make='Ford', model='Mustang Mach-E Premium', fuel='Electric'), 'sport', False),
    (dict(make='Chevrolet', model='Silverado 1500 LT'), 'sport', False),
    # Hyper
    (dict(make='Ferrari', model='296 GTB Base', price=350_000), 'hyper', True),
    (dict(make='Porsche', model='911 GT3 RS', price=320_000), 'hyper', True),
    (dict(make='Porsche', model='911 Carrera', price=120_000), 'hyper', False),
    (dict(make='Toyota', model='Corolla LE', price=22_000), 'hyper', False),
    (dict(make='Rolls-Royce', model='Cullinan', price=400_000), 'hyper', False),
    # Old Money
    (dict(make='Rolls-Royce', model='Ghost Base', color='Black'), 'old_money', True),
    (dict(make='Land Rover', model='Range Rover HSE', color='Silver'), 'old_money', True),
    (dict(make='Volvo', model='V90 Cross Country', color='Green'), 'old_money', True),
    (dict(make='Mercedes-Benz', model='450SL 450SL', year=1978, color='Brown'), 'old_money', True),
    (dict(make='Land Rover', model='Range Rover Evoque SE'), 'old_money', False),
    (dict(make='Ford', model='Ranger XLT'), 'old_money', False),
    (dict(make='Land Rover', model='Range'), 'old_money', False),
    (dict(make='Rolls-Royce', model='Ghost Base', color='Yellow'), 'old_money', False),
    (dict(make='Rolls-Royce', model='Cullinan Black Badge', color='Black'), 'old_money', False),
    (dict(make='Chevrolet', model='Camaro Z28', year=1979), 'old_money', False),
    # Daily Driver
    (dict(make='Toyota', model='Camry LE', year=2021), 'daily', True),
    (dict(make='Honda', model='CR-V EX-L', year=2019, transmission='CVT'), 'daily', True),
    (dict(make='Ford', model='Transit-350 XLT', year=2021), 'daily', False),
    (dict(make='Chevrolet', model='Silverado 2500 WT', year=2021), 'daily', False),
    (dict(make='Toyota', model='Corolla LE', year=2009), 'daily', False),
    # Highway Cruiser
    (dict(make='GMC', model='Yukon Denali'), 'cruiser', True),
    (dict(make='Lexus', model='LS 500 Base'), 'cruiser', True),
    (dict(make='Chevrolet', model='Silverado 2500 High Country'), 'cruiser', False),
    (dict(make='GMC', model='Yukon Denali', transmission='Manual'), 'cruiser', False),
    # Trail Rig
    (dict(make='Jeep', model='Wrangler Unlimited Rubicon', drivetrain='4WD'), 'trail', True),
    (dict(make='Ford', model='Bronco Badlands', drivetrain='4WD'), 'trail', True),
    (dict(make='Toyota', model='Tacoma TRD Pro', drivetrain='4WD'), 'trail', True),
    (dict(make='Ford', model='Bronco Sport Big Bend', drivetrain='AWD'), 'trail', False),
    (dict(make='Chevrolet', model='TrailBlazer LT', drivetrain='AWD'), 'trail', False),
    (dict(make='Jeep', model='Wrangler Sport', drivetrain='RWD'), 'trail', False),
    # Fuel Sipper
    (dict(make='Toyota', model='Prius LE', fuel='Hybrid'), 'sipper', True),
    (dict(make='Mitsubishi', model='Mirage ES', engine='1.2L'), 'sipper', True),
    (dict(make='Ford', model='F-150 XLT', engine='5L'), 'sipper', False),
    (dict(make='Ferrari', model='296 GTB Base', fuel='Hybrid', price=400_000), 'sipper', False),
    (dict(make='Porsche', model='Panamera E-Hybrid Turbo S', fuel='Hybrid'), 'sipper', False),
    (dict(make='Hyundai', model='IONIQ 5 SE', fuel='Electric'), 'sipper', True),
    # Sleeper
    (dict(make='Ford', model='Taurus SHO'), 'sleeper', True),
    (dict(make='Audi', model='S6 2.9T Premium Plus'), 'sleeper', True),
    (dict(make='Dodge', model='Charger Scat Pack Widebody'), 'sleeper', False),
    (dict(make='Audi', model='S6 2.9T Premium Plus', color='Orange'), 'sleeper', False),
    (dict(make='Audi', model='A6 45 Premium'), 'sleeper', False),
    # Budget Beater
    (dict(make='Honda', model='Civic LX', price=9_000, miles=110_000), 'budget', True),
    (dict(make='Honda', model='Civic LX', price=9_000, miles=210_000), 'budget', False),
    (dict(make='Chevrolet', model='Express 1500 LS', price=9_000, miles=90_000), 'budget', False),
]


@pytest.mark.parametrize('kw, vibe, expected', CASES,
                         ids=[f"{c[0]['make']} {c[0]['model']}->{c[1]}={c[2]}" for c in CASES])
def test_tagging(kw, vibe, expected):
    assert (vibe in tags_of(**kw)) is expected


def test_displacement_parsing():
    s = displacement_litres(pd.Series(['2L', '5.7L', 'V6', '4-Cylinder', 'Turbo', '1.6L']))
    assert s.tolist()[:2] == [2.0, 5.7] and s.tolist()[5] == 1.6 and s.iloc[2:5].isna().all()


ENC = fit_encoding(DATA)


@pytest.mark.parametrize('vibe', VIBES, ids=lambda v: v.key)
def test_preset_is_consistent(vibe):
    assert set(vibe.weights) == set(FEATURES)
    assert all(0.0 <= w <= 1.0 for w in vibe.weights.values())
    assert any(w > 0 for w in vibe.weights.values())
    for feature, value in vibe.picks.items():
        if feature in NUMERIC:
            if feature == 'Price(USD)':
                assert value in price_options(DATA['Price(USD)'].max())
        else:
            assert value in ENC.categories[feature], f"{vibe.key}: {feature}={value!r} not in data"


@pytest.mark.parametrize('vibe', VIBES, ids=lambda v: v.key)
def test_every_vibe_has_cars_and_filtering_keeps_only_them(vibe):
    tags = tag_listings(DATA)
    mask = tags[vibe.key].to_numpy()
    assert mask.sum() >= 5, f"{vibe.name} has only {mask.sum()} cars"
    X = encode(DATA, ENC)
    query = encode(DATA.iloc[[0]][FEATURES], ENC)[0]
    idx, _ = recommend(X, query, ENC, vibe.weights, k=5, candidates=mask)
    assert len(idx) == 5 and mask[idx].all()


def test_candidates_smaller_than_k_returns_only_candidates():
    X = encode(DATA, ENC)
    mask = np.zeros(len(DATA), dtype=bool)
    mask[[3, 7]] = True
    idx, _ = recommend(X, X[0], ENC, VIBES_BY_KEY['sport'].weights, k=5, candidates=mask)
    assert sorted(idx) == [3, 7]


def test_candidates_length_mismatch_rejected():
    X = encode(DATA, ENC)
    with pytest.raises(ValueError):
        recommend(X, X[0], ENC, VIBES_BY_KEY['sport'].weights, candidates=np.ones(3, dtype=bool))


from recommender import DEFAULT_WEIGHTS
from vibes import ANY, preset_values


COMMON = {col: DATA[col].astype(str).mode()[0] for col in ['State', 'Drivetrain', 'Fuel type', 'Transmission', 'Engine']}


@pytest.mark.parametrize('key', [ANY] + [v.key for v in VIBES])
def test_preset_values_cover_every_feature(key):
    picks, weights = preset_values(key, COMMON)
    assert set(picks) == set(FEATURES) and set(weights) == set(FEATURES)


def test_preset_values_apply_the_vibe_and_reset_the_rest():
    picks, weights = preset_values('hyper', COMMON)
    assert picks['Price(USD)'] == 400_000 and weights == VIBES_BY_KEY['hyper'].weights
    # Not specified by the vibe -> the most common value, never an oddity like CNG.
    assert (picks['State'], picks['Fuel type'], picks['Transmission']) == ('used', 'Gasoline', 'Automatic')
    any_picks, any_weights = preset_values(ANY, COMMON)
    assert any_weights == DEFAULT_WEIGHTS and any_picks['Price(USD)'] == 20_000
