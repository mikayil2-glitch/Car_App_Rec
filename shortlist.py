"""What the shortlist shows about each car, kept free of Streamlit so it can be tested.

The interface keeps three things apart:
- Eligibility (`eligible`): hard rules a listing must pass before ranking starts, namely
  the chosen vibe and the buyer's price limit. A listing that fails one never appears.
- Ranking (`rank_signals`): how close the listing is on the features that carry weight
  in recommender.py. Only those features are named, so the explanation matches the math.
- Facts (`key_facts`, `differences`): what the listing says, with no claim about why it
  was picked.
"""
import pandas as pd

from controls import WEIGHT_LABELS, display_engine, display_value

UNKNOWN = 'Unknown'


def eligible(prices: pd.Series, vibe_mask=None, vibe_name=None, max_price=None):
    """(boolean mask, steps) for the listings that pass every hard rule.

    `steps` is a list of (description, listings left) in the order the rules apply, so
    the page can say exactly where the inventory went. A listing with no price can't be
    confirmed under the limit, so it is excluded once a limit is set.
    """
    mask = pd.Series(True, index=prices.index)
    steps = [('listings', int(mask.sum()))]
    if vibe_mask is not None:
        mask &= pd.Series(vibe_mask, index=prices.index).astype(bool)
        steps.append((f'match {vibe_name}' if vibe_name else 'match the vibe', int(mask.sum())))
    if max_price is not None:
        mask &= prices.le(max_price).fillna(False)
        steps.append((f'are at or under ${max_price:,.0f}', int(mask.sum())))
    return mask.to_numpy(), steps


def is_unknown(value) -> bool:
    return value is None or (isinstance(value, float) and value != value) or str(value) == UNKNOWN


def key_facts(car) -> list:
    """The comparable facts shown on every card, always in this order.

    Chosen for coverage across the inventory: odometer (every listing), drivetrain (99%
    known) and gearbox (99% known). A missing value says so instead of leaving a gap.
    """
    mileage = car['Mileage']
    return [
        f"{int(mileage):,} mi" if not is_unknown(mileage) else 'Odometer not listed',
        car['Drivetrain'] if not is_unknown(car['Drivetrain']) else 'Drivetrain not listed',
        car['Transmission'] if not is_unknown(car['Transmission']) else 'Gearbox not listed',
    ]


# Odometer reading above which a listing marked "new" is flagged. In final_data.csv 95% of
# new listings show 88 mi or fewer (median 6); 142 show more than 1,000. Whether a car is
# legally new depends on whether it was ever titled, which the data doesn't record, so
# these stay "new" for ranking and the card asks the buyer to check instead.
NEW_MILEAGE_FLAG = 1000


def driven_new(car) -> bool:
    """A listing marked new whose odometer is well past delivery miles."""
    return car['State'] == 'new' and not is_unknown(car['Mileage']) and int(car['Mileage']) > NEW_MILEAGE_FLAG


def condition_check(car):
    """The warning a card shows for a driven "new" listing, or None."""
    if not driven_new(car):
        return None
    return (f"Listed as new with {int(car['Mileage']):,} mi; most new listings show under 100. "
            "Possibly a demo or loaner: ask whether it was ever titled and when the warranty started.")


def eligibility_note(car, vibe=None, max_price=None) -> str:
    """Why the listing was allowed into the ranking at all."""
    parts = [f"{vibe.emoji} {vibe.name}"] if vibe else []
    if max_price is not None:
        gap = int(max_price) - int(car['Price(USD)'])
        parts.append(f"at your ${int(max_price):,} limit" if gap == 0 else
                     f"${gap:,} below your ${int(max_price):,} limit")
    return ' · '.join(parts)


def rank_signals(target: dict, car, weights: dict) -> list:
    """Short (status, text) pairs for each weighted feature, heaviest first.

    status is 'match', 'miss', 'unverified' (the listing doesn't say) or 'near' (a number:
    price, odometer, year). Features with weight 0 are left out because they did not
    affect the order.
    """
    order = sorted((f for f in WEIGHT_LABELS if weights.get(f, 0) > 0), key=lambda f: -weights[f])
    signals = []
    for f in order:
        want, have = target[f], car[f]
        if f == 'Price(USD)':
            diff = int(have) - int(want)
            signals.append(('near', f"price on your ${int(want):,} target" if diff == 0 else
                            f"${abs(diff):,} {'over' if diff > 0 else 'under'} your ${int(want):,} price target"))
        elif f == 'Mileage':
            diff = int(have) - int(want)
            signals.append(('near', f"odometer on your {int(want):,} mi target" if diff == 0 else
                            f"{abs(diff):,} mi {'over' if diff > 0 else 'under'} your odometer target"))
        elif f == 'Year':
            diff = int(have) - int(want)
            signals.append(('near', f"{int(want)} model year, as asked" if diff == 0 else
                            f"{abs(diff)} yr {'newer' if diff > 0 else 'older'} than {int(want)}"))
        elif is_unknown(have):
            signals.append(('unverified', f"{WEIGHT_LABELS[f].lower()} not listed"))
        elif str(have) == str(want):
            # Ranked as new because the listing says so; the card's check row explains why
            # that is in doubt.
            shown = display_value(f, have) + (', as listed' if f == 'State' and driven_new(car) else '')
            signals.append(('match', shown))
        else:
            signals.append(('miss', f"{display_value(f, have)}, not {display_value(f, want)}"))
    return signals


def differences(first, car) -> list:
    """How `car` differs from the first recommendation, from the listing data only."""
    out = []
    price = int(car['Price(USD)']) - int(first['Price(USD)'])
    if price:
        out.append(f"${abs(price):,} {'more' if price > 0 else 'less'}")
    miles = int(car['Mileage']) - int(first['Mileage'])
    if miles:
        out.append(f"{abs(miles):,} {'more' if miles > 0 else 'fewer'} miles")
    years = int(car['Year']) - int(first['Year'])
    if years:
        out.append(f"{abs(years)} yr {'newer' if years > 0 else 'older'}")
    names = {'Drivetrain': 'drivetrain', 'Transmission': 'gearbox', 'Fuel type': 'fuel', 'State': 'condition'}
    pairs = [(names[col], car[col], first[col], display_value(col, car[col]), display_value(col, first[col]))
             for col in names]
    engine = display_engine(car['Engine'], car['Engine size (L)'])
    first_engine = display_engine(first['Engine'], first['Engine size (L)'])
    pairs.append(('engine', car['Engine'], first['Engine'], engine, first_engine))
    for name, have, other, shown, other_shown in pairs:
        if shown == other_shown:
            continue
        if is_unknown(have):
            out.append(f"{name} not listed")  # an unknown value is not a difference we can claim
        elif is_unknown(other):
            out.append(f"{shown} ({name} not listed on #1)")
        else:
            out.append(f"{shown} vs {other_shown}")
    return out
