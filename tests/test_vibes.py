"""Vibe tagging on hand-written listings (expected tags decided by car knowledge, not by the code),
plus checks that each preset is internally consistent and that vibe filtering works."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from controls import price_options
from listings import load_listings
from recommender import FEATURES, NUMERIC, encode, fit_encoding, recommend
from vibes import VIBES, VIBES_BY_KEY, tag_listings

# The same cleaned listings the app uses (duplicates and impossible odometers removed).
DATA, _ = load_listings(Path(__file__).resolve().parent.parent / 'final_data.csv')


def car(make, model, year=2020, price=40_000, miles=20_000, drivetrain='AWD', fuel='Gasoline',
        transmission='Automatic', engine='6-Cylinder', color='Black', state='used'):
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
    (dict(make='Hyundai', model='Kona N N LINE'), 'sport', False),  # real listing text, upper case
    (dict(make='Mercedes-Benz', model='C 300 AMG Line'), 'sport', False),
    (dict(make='Ford', model='Mustang Mach-E Premium', fuel='Electric'), 'sport', False),
    (dict(make='Chevrolet', model='Silverado 1500 LT'), 'sport', False),
    # Supercar: exotic, mostly mid-engined performance cars
    (dict(make='Ferrari', model='296 GTB Base', year=2023, price=350_000), 'super', True),
    (dict(make='Ferrari', model='SF90 Spider Base', year=2022, price=700_000), 'super', True),  # 986 hp, under the ~1000 hp line
    (dict(make='Ferrari', model='F12berlinetta Base', year=2014, price=230_000), 'super', True),
    (dict(make='Lamborghini', model='Huracan EVO EVO Spyder', year=2020, price=240_000), 'super', True),
    (dict(make='Lamborghini', model='Aventador SVJ Roadster', year=2021, price=800_000), 'super', True),
    (dict(make='McLaren', model='720S Performance', year=2019, price=250_000), 'super', True),
    (dict(make='Audi', model='R8 5.2 V10', year=2017, price=140_000), 'super', True),
    (dict(make='Acura', model='NSX Base', year=2017, price=140_000), 'super', True),
    (dict(make='Chevrolet', model='Corvette Z06', year=2023, price=110_000), 'super', True),
    (dict(make='Maserati', model='MC20 Base', year=2022, price=185_000), 'super', True),
    # ...and exotic badges or big prices that are NOT supercars
    (dict(make='Ferrari', model='Roma Coupe', year=2022, price=270_000), 'super', False),        # front-engine GT
    (dict(make='Ferrari', model='Portofino M Base', year=2022, price=300_000), 'super', False),
    (dict(make='Ferrari', model='California T', year=2016, price=130_000), 'super', False),
    (dict(make='Ferrari', model='GTC4Lusso V8', year=2018, price=240_000), 'super', False),
    (dict(make='Lamborghini', model='Urus Performante', year=2023, price=320_000), 'super', False),  # SUV
    (dict(make='McLaren', model='GT Luxe', year=2021, price=155_000), 'super', False),          # McLaren's GT
    (dict(make='Chevrolet', model='Corvette Z06', year=2019, price=80_000), 'super', False),   # front-engine C7
    (dict(make='Nissan', model='GT-R Premium', year=2021, price=338_000), 'super', False),
    (dict(make='Porsche', model='911 Turbo S', year=2022, price=250_000), 'super', False),
    (dict(make='Lamborghini', model='Revuelto Base', year=2024, price=830_000), 'super', False),  # it's a hypercar
    # Hypercar: ~1000 hp or limited-run halo cars
    (dict(make='Bugatti', model='Chiron Fully Exposed Carbon', year=2018, price=3_350_000), 'hyper', True),
    (dict(make='Koenigsegg', model='Regera Regera', year=2021, price=4_000_000), 'hyper', True),
    (dict(make='Lamborghini', model='Revuelto Base', year=2024, price=830_000), 'hyper', True),
    (dict(make='Ferrari', model='LaFerrari', year=2015, price=4_000_000), 'hyper', True),
    (dict(make='McLaren', model='P1 Base', year=2014, price=1_500_000), 'hyper', True),
    (dict(make='Porsche', model='918 Spyder', year=2015, price=1_800_000), 'hyper', True),
    (dict(make='Ferrari', model='SF90 Spider Base', year=2022, price=700_000), 'hyper', False),
    (dict(make='Lamborghini', model='Aventador SVJ Roadster', year=2021, price=800_000), 'hyper', False),
    (dict(make='Nissan', model='GT-R Premium', year=2021, price=338_000), 'hyper', False),  # price alone isn't enough
    (dict(make='Porsche', model='911 GT3 RS', price=320_000), 'hyper', False),
    (dict(make='Ferrari', model='Roma Coupe', year=2022, price=270_000), 'hyper', False),
    (dict(make='Rolls-Royce', model='Cullinan', price=400_000), 'hyper', False),
    (dict(make='Mercedes-Benz', model='GLE 350 Base', price=60_000), 'hyper', False),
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
    (dict(make='Ford', model='F-150 XLT', engine='8-Cylinder'), 'sipper', False),
    # Small turbo gas engines are not sippers (no mpg data to tell them from frugal ones).
    (dict(make='Ford', model='Bronco Sport Big Bend', engine='3-Cylinder'), 'sipper', False),
    (dict(make='Chevrolet', model='Trax LT', engine='3-Cylinder'), 'sipper', False),
    (dict(make='Toyota', model='RAV4 Hybrid XLE', engine='4-Cylinder', fuel='Hybrid'), 'sipper', True),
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
    # Hypercars are genuinely rare (4 listings); every other vibe has plenty.
    assert mask.sum() >= (3 if vibe.key == 'hyper' else 5), f"{vibe.name} has only {mask.sum()} cars"
    X = encode(DATA, ENC)
    query = encode(DATA.iloc[[0]][FEATURES], ENC)[0]
    idx, _ = recommend(X, query, ENC, vibe.weights, k=5, candidates=mask)
    assert len(idx) == min(5, mask.sum()) and mask[idx].all()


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
    assert picks['Price(USD)'] == 1_000_000 and weights == VIBES_BY_KEY['hyper'].weights
    # Not specified by the vibe -> the most common value, never an oddity like CNG.
    assert (picks['State'], picks['Fuel type'], picks['Transmission']) == ('used', 'Gasoline', 'Automatic')
    any_picks, any_weights = preset_values(ANY, COMMON)
    assert any_weights == DEFAULT_WEIGHTS and any_picks['Price(USD)'] == 20_000


def test_supercar_and_hypercar_never_overlap():
    tags = tag_listings(DATA)
    assert not (tags['super'] & tags['hyper']).any()
