"""Shopping "vibes": enthusiast categories built from the columns we actually have.

The data has no horsepower, 0-60, handling, comfort or body-style columns, so every
vibe is a documented heuristic over Make, Model/trim text, Year, Price, Mileage,
Drivetrain, Transmission, Fuel type, Engine and Exterior color. Tags are estimates
from names, not measured specs, and the app says so.

Matching rules:
- Trim/model keywords match whole tokens only. A token boundary is anything that is
  not a letter, digit or hyphen, so "GT" matches "Mustang GT" but not "GTI",
  "GT-Line" or "Sportage"; "Si" matches "Civic Si" but not "Silverado".
- Matching is case-sensitive because the listings use the makers' own casing
  ("SS", "Si", "ST"), and lowercase versions of those letters appear inside words.
- Some badge-like trims are deliberately NOT performance: "Sport", "M Sport",
  "F Sport", "R-Line", "N Line", "GT-Line", "AMG Line", "S line". They are
  appearance packages on ordinary cars.
"""

from dataclasses import dataclass, field

import pandas as pd


def words(*alternatives: str) -> str:
    """Regex matching any alternative as a whole token (letters/digits/hyphens are inside a token)."""
    return r'(?<![\w-])(?:' + '|'.join(alternatives) + r')(?![\w-])'


def model_has(df: pd.DataFrame, pattern: str) -> pd.Series:
    return df['Model'].astype(str).str.contains(pattern, regex=True)


def make_is(df: pd.DataFrame, *makes: str) -> pd.Series:
    return df['Make'].isin(makes)


COMMERCIAL = words('Sprinter', r'Transit(?:-\d+)?', 'Transit Connect', 'ProMaster', 'Express', 'Savana',
                   'Metris', 'NV', 'NV200', 'E-Series', 'Econoline', 'City Express', 'Cargo')
# Heavy-duty pickups: work trucks even in luxury trims (Silverado 2500 High Country).
HEAVY_DUTY = words('2500', '3500', '4500', '5500', 'F-250', 'F-350', 'F-450', 'HD', '2500HD', '3500HD',
                   'Super Duty')

EXOTIC_MAKES = ('Ferrari', 'Lamborghini', 'McLaren', 'Koenigsegg', 'Bugatti', 'Pagani')

LOUD_COLORS = ('Red', 'Yellow', 'Orange', 'Purple', 'Pink')
FLASHY_TRIMS = words('Black Badge', 'Mansory', 'Brabus', 'Widebody', 'Novitec')


# ---------------------------------------------------------------- tag rules

def is_sport(df):
    sports_models = words(
        'Miata', 'MX-5', 'GR86', 'BRZ', 'FR-S', '911', 'Cayman', 'Boxster', '718', 'Corvette',
        'Supra', 'Camaro', 'Challenger', 'GT-R', '350Z', '370Z', 'R8', 'NSX', 'Elise', 'Exige',
        'Evora', 'Emira', 'F-Type', 'Vantage', 'DBS', 'DB11', 'DB12', 'Viper', 'Stinger')
    perf_trims = words(
        'GTI', 'GLI', 'Golf R', 'Type R', 'Type S', 'Si', 'SRT', 'SRT8', 'Hellcat', 'Scat Pack',
        'Shelby', 'GT350', 'GT500', 'Mach 1', 'ZL1', 'Z06', 'Z28', 'SS', '1LE', 'Nismo', 'STI', 'WRX',
        'Trackhawk', 'Blackwing', 'GT3', 'GT4', 'SHO', 'Polestar')
    # Trims that are only performance on some nameplates: "GT" is also a family-crossover trim
    # (Dodge Journey GT, Maserati Grecale GT), "ST" is also Ram's base work-truck trim, and
    # "Turbo S" is also a Mazda CX-90 trim.
    gt = model_has(df, words('GT')) & model_has(df, words(
        'Mustang', 'Continental', 'AMG', 'e-tron', 'Celica', 'Eclipse', 'G8', 'Charger', 'Forte', 'EV6',
        'Stinger', 'Camaro'))
    ford_st = make_is(df, 'Ford') & model_has(df, words('ST')) & ~model_has(df, words('ST Line', 'ST-Line'))
    porsche_turbo = make_is(df, 'Porsche') & model_has(df, words('Turbo', 'Turbo S', 'GTS'))
    bmw_competition = make_is(df, 'BMW') & model_has(df, words('Competition'))
    ford_gt = make_is(df, 'Ford') & model_has(df, r'^GT(?![\w-])')
    mustang = model_has(df, words('Mustang')) & ~model_has(df, words('Mach-E'))
    bmw_m = make_is(df, 'BMW') & model_has(df, r'(?<![\w-])M\d|(?<![\w-])X\d M(?![\w-])')
    amg = make_is(df, 'Mercedes-Benz') & model_has(df, r'(?<![\w-])AMG(?![\w-])(?! Line)')
    audi_s_rs = make_is(df, 'Audi') & model_has(df, words(r'S\d', r'RS ?\d', r'SQ\d', r'RS Q8', 'TT RS', 'TTS'))
    cadillac_v = make_is(df, 'Cadillac') & model_has(df, r'(?<![\w-])(?:CTS|CT4|CT5|ATS)-?V(?![\w-])')
    hyundai_n = make_is(df, 'Hyundai') & model_has(df, words('N')) & ~model_has(df, words('N Line', 'N LINE'))
    toyota_86 = make_is(df, 'Toyota', 'Scion') & model_has(df, words('86'))
    nissan_z = make_is(df, 'Nissan') & model_has(df, r'^Z(?![\w-])')
    return (model_has(df, sports_models) | model_has(df, perf_trims) | mustang | bmw_m | amg
            | audi_s_rs | cadillac_v | hyundai_n | toyota_86 | nissan_z
            | gt | ford_st | porsche_turbo | bmw_competition | ford_gt
            | make_is(df, *EXOTIC_MAKES, 'Lotus')) & ~model_has(df, COMMERCIAL)


# Supercar vs hypercar. There is no official definition; these lines follow the most-cited
# press usage (Autocar, Gear Patrol, The Drive, Hagerty, evo):
# - Hypercar: the top tier above supercars, roughly 1,000 hp or a limited-run halo car
#   (Chiron, Koenigsegg, LaFerrari, P1, 918, Revuelto). Price alone does not make one:
#   a $338k GT-R listing is still a GT-R.
#   The Ferrari SF90 (986 hp, 1,000 metric cv) stays a supercar: it is a series-production
#   car at about half the ~$1M hypercar price point, and Top Gear and Autocar both launched
#   it as a "hybrid supercar". Limited production is the trait definitions agree on most.
#   This inventory therefore holds only 4 hypercars; the app says so instead of padding
#   the list (checked 2026-12-10).
# - Supercar: exotic, usually mid-engined performance cars (Huracan, 488, 720S, R8, NSX,
#   C8 Z06, MC20) and the front-engined V12 berlinettas (812, F12).
# - Neither: front-engined GTs (Ferrari Roma, Portofino, California, GTC4Lusso, FF;
#   McLaren GT) and SUVs (Lamborghini Urus), even though they wear exotic badges.
HYPER_MAKES = ('Bugatti', 'Koenigsegg', 'Pagani', 'Rimac')


def is_hyper(df):
    return (make_is(df, *HYPER_MAKES)
            | (make_is(df, 'Ferrari') & model_has(df, words('LaFerrari', 'Enzo', 'F40', 'F50', 'F80')))
            | (make_is(df, 'McLaren') & model_has(df, words('P1', 'Senna', 'Speedtail', 'Elva', 'W1')))
            | (make_is(df, 'Lamborghini') & model_has(df, words('Revuelto', 'Sian', 'Sián', 'Veneno',
                                                                 'Centenario')))
            | (make_is(df, 'Porsche') & model_has(df, words('918', 'Carrera GT')))
            | (make_is(df, 'Mercedes-Benz') & model_has(df, words('AMG ONE', 'AMG One')))
            | (make_is(df, 'Aston Martin') & model_has(df, words('Valkyrie'))))


def is_supercar(df):
    ferrari = make_is(df, 'Ferrari') & model_has(df, r'^(?:Dino )?' + words(
        '308', '328', '348', 'F355', '355', '360', 'F430', '430', '458', '488', 'F8', '296', 'SF90',
        'Testarossa', '512', 'F512', '550', '575', '575M', '599', 'F12', 'F12berlinetta', 'F12tdf', '812',
        'Daytona SP3', '12Cilindri')) & ~model_has(df, words('GT4'))  # Dino 308 GT4 is a 2+2
    lamborghini = make_is(df, 'Lamborghini') & model_has(df, words(
        'Huracan', 'Huracán', 'Gallardo', 'Aventador', 'Murcielago', 'Murciélago', 'Diablo', 'Countach',
        'Temerario', 'Reventon'))
    mclaren_gt = model_has(df, r'^GTS?(?![\w-])')  # McLaren GT / GTS: the brand's grand tourer
    mclaren = make_is(df, 'McLaren') & ~mclaren_gt
    corvette = (make_is(df, 'Chevrolet') & model_has(df, words('Corvette'))
                & model_has(df, words('Z06', 'ZR1', 'ZR1X')) & (df['Year'] >= 2023))  # mid-engine C8 only
    ford_gt = make_is(df, 'Ford') & model_has(df, r'^GT(?![\w-])') & df['Year'].isin(
        [2005, 2006, *range(2017, 2023)])
    others = ((make_is(df, 'Audi') & model_has(df, words('R8')))
              | (make_is(df, 'Acura', 'Honda') & model_has(df, words('NSX')))
              | (make_is(df, 'Maserati') & model_has(df, words('MC20', 'MCPura', 'MC12')))
              | (make_is(df, 'Mercedes-Benz') & model_has(df, words('SLS', 'SLR', 'Black Series')))
              | (make_is(df, 'Lexus') & model_has(df, words('LFA'))))
    return (ferrari | lamborghini | mclaren | corvette | ford_gt | others) & ~is_hyper(df)


def is_old_money(df):
    range_rover = model_has(df, words('Range Rover')) & ~model_has(df, words('Evoque', 'Velar'))
    s_class = make_is(df, 'Mercedes-Benz') & model_has(df, words('S-Class', 'Maybach', r'S \d{3}', r'S\d{3}'))
    defender = make_is(df, 'Land Rover') & model_has(df, words('Defender'))
    p911 = make_is(df, 'Porsche') & model_has(df, words('911'))
    wagon = (make_is(df, 'Mercedes-Benz', 'Volvo', 'Audi', 'BMW')
             & model_has(df, words('Wagon', 'Estate', 'Avant', 'Allroad', 'All-Terrain', 'V60', 'V70', 'V90',
                                   'Sports Wagon')))
    classic = (df['Year'] < 1990) & make_is(
        df, 'Mercedes-Benz', 'Rolls-Royce', 'Bentley', 'Jaguar', 'Porsche', 'Land Rover', 'Volvo', 'BMW',
        'Austin', 'Triumph', 'Alfa Romeo', 'Aston Martin', 'Maserati')
    base = (make_is(df, 'Rolls-Royce', 'Bentley', 'Aston Martin') | range_rover | s_class | defender
            | p911 | wagon | classic)
    loud = df['Exterior color'].isin(LOUD_COLORS) | model_has(df, FLASHY_TRIMS)
    return base & ~loud


def is_daily_driver(df):
    mainstream = make_is(df, 'Toyota', 'Honda', 'Mazda', 'Hyundai', 'Kia', 'Subaru', 'Nissan', 'Volkswagen',
                         'Chevrolet', 'Ford', 'Buick', 'MINI')
    return (mainstream & df['Transmission'].isin(['Automatic', 'CVT']) & (df['Year'] >= 2015)
            & ~model_has(df, COMMERCIAL) & ~model_has(df, HEAVY_DUTY) & ~is_trail_rig(df))


def is_highway_cruiser(df):
    comfort_trims = words('Limited', 'Platinum', 'Denali', 'Lariat', 'King Ranch', 'Calligraphy', 'Reserve',
                          'Signature', 'Overland', 'Summit', 'High Country', 'Pinnacle', 'Ultimate',
                          'Black Label', 'Autograph', 'Prestige')
    flagships = (
        (make_is(df, 'Lexus') & model_has(df, words('LS', 'ES', 'LX', 'GX', r'LS \d{3}h?', r'ES \d{3}h?',
                                                     r'LX \d{3}', r'GX \d{3}')))
        | (make_is(df, 'Genesis') & model_has(df, words('G80', 'G90', 'GV80')))
        | (make_is(df, 'Lincoln') & model_has(df, words('Navigator', 'Aviator', 'Continental')))
        | (make_is(df, 'Cadillac') & model_has(df, words('Escalade', 'CT6', 'XT6')))
        | (make_is(df, 'Mercedes-Benz') & model_has(df, words('S-Class', 'E-Class', 'Maybach', r'S \d{3}',
                                                               r'E \d{3}', r'GLS \d{3}')))
        | (make_is(df, 'BMW') & model_has(df, words(r'7\d\d[a-z]*', r'5\d\d[a-z]*', '7 Series', 'X7')))
        | (make_is(df, 'Audi') & model_has(df, words('A6', 'A8', 'Q7', 'Q8')))
        | (make_is(df, 'Volvo') & model_has(df, words('S90', 'XC90')))
        | make_is(df, 'Rolls-Royce', 'Bentley'))
    return ((model_has(df, comfort_trims) | flagships)
            & df['Transmission'].isin(['Automatic', 'CVT']) & ~model_has(df, COMMERCIAL)
            & ~model_has(df, HEAVY_DUTY))


def is_trail_rig(df):
    off_road_trims = words('Rubicon', 'Trailhawk', 'TRD Pro', 'TRD Off-Road', 'Raptor', 'Tremor', 'AT4', 'AT4X',
                           'ZR2', 'Trail Boss', 'Wilderness', 'Pro-4X', 'PRO-4X', 'Badlands', 'Sasquatch',
                           'Mojave', 'Willys', 'Power Wagon', 'TRX', 'Bison', 'Xtreme')
    off_road_models = words('Wrangler', 'Gladiator', '4Runner', 'Land Cruiser', 'Defender', 'G-Class',
                            r'G \d{2,3}', 'Xterra', 'FJ Cruiser', 'H1', 'H2', 'Grenadier', 'R1T', 'R1S')
    bronco = model_has(df, words('Bronco')) & ~model_has(df, words('Bronco Sport'))
    return (df['Drivetrain'].isin(['4WD', 'AWD'])
            & (model_has(df, off_road_trims) | model_has(df, off_road_models) | bronco))


def is_fuel_sipper(df):
    """EVs always; hybrids only when they aren't performance cars.

    Performance hybrids (Ferrari 296 GTB, Panamera Turbo S E-Hybrid) use the battery
    for power, not mileage, so they don't belong next to a Prius.

    Small gas engines are deliberately NOT included. The data has no fuel-economy
    column, and the engine text is cut off at 64 characters, often before "turbo",
    so a 35 mpg Versa 1.6 can't be told apart from a 28 mpg turbocharged 1.5 L
    crossover. A rule that can't separate those would mislabel thousands of listings.
    """
    electric = df['Fuel type'] == 'Electric'
    hybrid = df['Fuel type'] == 'Hybrid'
    return electric | (hybrid & ~is_sport(df))


def is_sleeper(df):
    """Ordinary-looking sedans, wagons and family SUVs that are secretly fast (curated list)."""
    curated = (
        model_has(df, words('Taurus SHO', 'SHO'))
        | (make_is(df, 'Chevrolet') & model_has(df, r'^(?:SS|Impala SS)(?![\w-])'))
        | (make_is(df, 'Kia') & model_has(df, words('Stinger GT', 'Stinger GT1', 'Stinger GT2')))
        | (make_is(df, 'Genesis') & model_has(df, words('3.3T')))
        | (make_is(df, 'Audi') & model_has(df, words(r'S[4-8]', r'RS ?[67]')))
        | (make_is(df, 'Mercedes-Benz') & model_has(df, words(r'(?:AMG )?[CES] (?:43|53|55|63)')))
        | (make_is(df, 'Lexus') & model_has(df, words('IS F', 'GS F', 'IS 500')))
        | (make_is(df, 'Cadillac') & model_has(df, r'(?<![\w-])(?:CTS|CT4|CT5|ATS)-?V(?![\w-])'))
        | (make_is(df, 'Volkswagen') & model_has(df, words('Jetta GLI', 'GLI', 'Golf R')))
        | (make_is(df, 'Subaru') & model_has(df, words('WRX')))
        | (make_is(df, 'Dodge', 'Chrysler', 'Jeep')
           & model_has(df, words('Charger', '300', 'Durango', 'Grand Cherokee'))
           & model_has(df, words('SRT', 'SRT8', 'Hellcat', 'Scat Pack', 'Trackhawk')))
        | (make_is(df, 'BMW') & model_has(df, words(r'M550i', r'M550i xDrive', r'M760i', r'540i'))))
    # A sleeper has to look plain: no loud paint, no widebody kit.
    return (curated & ~df['Exterior color'].isin(['Yellow', 'Orange', 'Purple', 'Pink'])
            & ~model_has(df, words('Widebody')))


def is_budget_beater(df):
    return (df['Price(USD)'] <= 15_000) & (df['Mileage'] <= 150_000) & ~model_has(df, COMMERCIAL)


# ---------------------------------------------------------------- presets

@dataclass(frozen=True)
class Vibe:
    key: str
    name: str
    emoji: str
    tagline: str
    rule: object  # callable(DataFrame) -> boolean Series
    picks: dict = field(default_factory=dict)    # default sidebar picks (categories and target numbers)
    weights: dict = field(default_factory=dict)  # importance weights; 0 = "doesn't matter"
    why: str = ''


_ZERO = {'State': 0.0, 'Drivetrain': 0.0, 'Fuel type': 0.0, 'Transmission': 0.0, 'Engine': 0.0,
         'Mileage': 0.0, 'Year': 0.0, 'Price(USD)': 0.0}


_KEYWORD_TO_FEATURE = {'Fuel_type': 'Fuel type', 'Price': 'Price(USD)'}


def _w(**kw):
    """Weights dict: every feature 0 ("doesn't matter") unless given."""
    out = dict(_ZERO)
    for key, value in kw.items():
        feature = _KEYWORD_TO_FEATURE.get(key, key)
        if feature not in out:
            raise KeyError(f"Unknown feature {key!r}")
        out[feature] = value
    return out


VIBES = [
    Vibe('sport', 'Sport', '🏁', 'Built for back roads.', is_sport,
         picks={'Drivetrain': 'RWD', 'Transmission': 'Manual', 'Fuel type': 'Gasoline',
                'Mileage': 20_000, 'Year': 2020, 'Price(USD)': 50_000},
         weights=_w(Drivetrain=0.25, Transmission=0.15, Fuel_type=0.1, Mileage=0.1, Year=0.1, Price=0.3),
         why='Driver\'s cars: RWD and a stick get a bonus, but AWD/automatic sports cars still qualify.'),
    Vibe('super', 'Supercar', '🏎️', 'Poster on your bedroom wall.', is_supercar,
         picks={'Mileage': 5_000, 'Year': 2021, 'Price(USD)': 250_000},
         weights=_w(Mileage=0.2, Year=0.2, Price=0.3),
         why='Exotic, mostly mid-engined performance cars: Huracan, 488/F8/296, 720S, R8, NSX, C8 Z06, '
             'MC20. Front-engined GTs (Roma, Portofino, McLaren GT) and the Urus SUV are not supercars.'),
    Vibe('hyper', 'Hypercar', '🚀', 'The top 1% of supercars.', is_hyper,
         picks={'Mileage': 1_000, 'Year': 2022, 'Price(USD)': 1_000_000},
         weights=_w(Mileage=0.2, Year=0.2, Price=0.3),
         why='Around 1,000 hp or a limited-run halo car: Bugatti, Koenigsegg, Pagani, LaFerrari, P1, 918, '
             'Revuelto. Very few for sale, so expect fewer than 5 results.'),
    Vibe('old_money', 'Old Money', '🎩', 'Quiet luxury. Doesn\'t need to shout.', is_old_money,
         picks={'Transmission': 'Automatic', 'Mileage': 15_000, 'Year': 2019, 'Price(USD)': 150_000},
         weights=_w(Transmission=0.05, Mileage=0.1, Year=0.05, Price=0.15),
         why='Heritage and restraint over spec sheets; year barely matters because classics belong here.'),
    Vibe('daily', 'Daily Driver', '☕', 'Gets you there, every day.', is_daily_driver,
         picks={'State': 'used', 'Transmission': 'Automatic', 'Fuel type': 'Gasoline',
                'Mileage': 30_000, 'Year': 2021, 'Price(USD)': 22_000},
         weights=_w(State=0.1, Transmission=0.1, Fuel_type=0.05, Mileage=0.3, Year=0.2, Price=0.3),
         why='Reliable mainstream makes, automatic, recent and low miles at a sensible price.'),
    Vibe('cruiser', 'Highway Cruiser', '🛣️', 'Eats miles for breakfast.', is_highway_cruiser,
         picks={'Drivetrain': 'AWD', 'Transmission': 'Automatic',
                'Mileage': 25_000, 'Year': 2021, 'Price(USD)': 45_000},
         weights=_w(Drivetrain=0.1, Transmission=0.1, Mileage=0.2, Year=0.2, Price=0.3),
         why='Top comfort trims and luxury flagships with an automatic.'),
    Vibe('trail', 'Trail Rig', '⛰️', 'Pavement is optional.', is_trail_rig,
         picks={'Drivetrain': '4WD', 'Mileage': 30_000, 'Year': 2020, 'Price(USD)': 45_000},
         weights=_w(Drivetrain=0.3, Mileage=0.15, Year=0.15, Price=0.3),
         why='Real off-road models and trims with 4WD/AWD; 4WD ranks higher than AWD.'),
    Vibe('sipper', 'Fuel Sipper', '🍃', 'Waves at gas stations.', is_fuel_sipper,
         picks={'Fuel type': 'Hybrid', 'Mileage': 30_000, 'Year': 2021, 'Price(USD)': 25_000},
         weights=_w(Fuel_type=0.2, Mileage=0.2, Year=0.2, Price=0.3),
         why='EVs and hybrids. Small gas engines aren\'t included: without fuel-economy data we '
             'can\'t tell a frugal 1.6 from a thirsty turbo crossover.'),
    Vibe('sleeper', 'Sleeper', '😴', 'Looks like a commuter, hits like a muscle car.', is_sleeper,
         picks={'Fuel type': 'Gasoline', 'Drivetrain': 'AWD',
                'Mileage': 30_000, 'Year': 2019, 'Price(USD)': 45_000},
         weights=_w(Fuel_type=0.05, Drivetrain=0.1, Mileage=0.15, Year=0.15, Price=0.3),
         why='A curated list of plain-looking sedans, wagons and family SUVs with serious engines.'),
    Vibe('budget', 'Budget Beater', '💸', 'Cheap, cheerful, runs.', is_budget_beater,
         picks={'Transmission': 'Automatic', 'Mileage': 80_000, 'Year': 2012, 'Price(USD)': 8_000},
         weights=_w(Transmission=0.1, Mileage=0.3, Year=0.1, Price=0.5),
         why='$15k or less with under 150k miles; price dominates the ranking.'),
]

VIBES_BY_KEY = {v.key: v for v in VIBES}


def tag_listings(df: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per vibe key, aligned with df's index."""
    return pd.DataFrame({v.key: v.rule(df).fillna(False).astype(bool) for v in VIBES}, index=df.index)


def tag_coverage(tags: pd.DataFrame) -> pd.Series:
    """Share of listings carrying each tag."""
    return tags.mean().rename(lambda k: VIBES_BY_KEY[k].name)


ANY = 'any'
# Sidebar starting values when no vibe is chosen (the app's original defaults).
BASE_NUMERIC_PICKS = {'Mileage': 10_000, 'Year': 2020, 'Price(USD)': 20_000}


def preset_values(key: str, common: dict):
    """Full sidebar state for a vibe: (picks for every feature, weights for every feature).

    `common` maps each categorical feature to its most common value in the listings.
    Anything the vibe doesn't specify falls back to those, so switching vibes never
    leaves a previous vibe's settings behind, and unused dropdowns show a typical
    value (Used, Gasoline, Automatic) instead of an alphabetical oddity like CNG.
    """
    from recommender import CATEGORICAL, DEFAULT_WEIGHTS  # local import keeps vibes.py usable alone

    picks = {col: common[col] for col in CATEGORICAL}
    picks.update(BASE_NUMERIC_PICKS)
    if key == ANY:
        return picks, dict(DEFAULT_WEIGHTS)
    vibe = VIBES_BY_KEY[key]
    picks.update(vibe.picks)
    return picks, dict(vibe.weights)
