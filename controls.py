"""Options for the sidebar controls, kept separate from Streamlit so they can be tested."""


def price_options(max_price: float) -> list:
    """Tiered price stops: fine steps where most cars are, coarse steps for exotics.

    $1k steps to $100k, $10k steps to $500k, then $100k steps until the most
    expensive listing is covered. A single linear slider to ~$4M would make the
    $20k-$60k range (where most listings sit) impossible to hit precisely.
    """
    stops = list(range(0, 100_000, 1_000))
    stops += list(range(100_000, 500_000, 10_000))
    top = 500_000
    while True:
        stops.append(top)
        if top >= max_price:
            return stops
        top += 100_000


# Enthusiast labels, each with a tooltip a non-car person also understands.
# Keys are the data's column names.
LABELS = {
    'State': 'Condition',
    'Drivetrain': 'Drivetrain (FWD / RWD / AWD / 4WD)',
    'Fuel type': 'Fuel',
    'Transmission': 'Gearbox',
    'Engine': 'Engine',
    'Mileage': 'Odometer (miles)',
    'Year': 'Model year',
    'Price(USD)': 'Price target',
}

HELP = {
    'State': "New, used, or certified pre-owned (a used car inspected and warrantied by the "
             "manufacturer's dealer).",
    'Drivetrain': "Which wheels the engine drives. FWD: front wheels, efficient and fine in rain. "
                  "RWD: rear wheels, the classic sports-car layout. AWD: all four automatically, "
                  "extra grip in snow. 4WD: all four with low-range gearing, built for off-road.",
    'Fuel type': "What it runs on. Hybrids pair gas with a battery; Electric is battery-only; "
                 "Flex Fuel can also burn E85 ethanol.",
    'Transmission': "Automatic shifts for you. CVT is an automatic with no fixed gears: smooth and "
                    "efficient. Manual is a stick shift with a clutch pedal; you shift yourself. "
                    "Dual-clutch gearboxes count as Automatic. Unknown means the listing didn't say.",
    'Engine': "Number of cylinders (more usually means more power and more fuel used). "
              "Electric means no gas engine. Unknown means the listing didn't say.",
    'Mileage': "Miles already driven. We look for cars near this number.",
    'Year': "The car's model year. We look for cars near this year.",
    'Price(USD)': "We look for cars near this price; it is a target, not a hard maximum.",
}

WEIGHT_LABELS = {
    'Price(USD)': 'Price', 'Mileage': 'Odometer', 'Year': 'Model year', 'Drivetrain': 'Drivetrain',
    'Transmission': 'Gearbox', 'Fuel type': 'Fuel', 'Engine': 'Engine', 'State': 'Condition',
}

WEIGHT_HELP = {f: f"How much {WEIGHT_LABELS[f].lower()} matters when ranking. "
                  "0 = doesn't matter at all, 1 = matters most." for f in LABELS}

CONDITION_NAMES = {'new': 'New', 'used': 'Used', 'certified': 'Certified pre-owned'}


def fit_picks(picks: dict, years: tuple, prices: list, categories: dict, common: dict) -> dict:
    """A vibe's preset adjusted to what the sidebar can show for the loaded listings.

    Presets are written for the full inventory. On a smaller dataset a preset year can sit
    outside the year slider, a price outside the price stops, or a dropdown value can be
    missing, and Streamlit then refuses to draw the control. Year is clamped to `years`
    (min, max), price moves to the nearest stop in `prices`, and a missing category falls
    back to the most common one. Values that already fit are returned unchanged.
    """
    fitted = dict(picks)
    if 'Year' in fitted:
        fitted['Year'] = min(max(int(fitted['Year']), years[0]), years[1])
    if 'Price(USD)' in fitted:
        fitted['Price(USD)'] = min(prices, key=lambda stop: abs(stop - fitted['Price(USD)']))
    for col, options in categories.items():
        if col in fitted and fitted[col] not in options:
            fitted[col] = common[col]
    return fitted


def display_value(feature: str, value) -> str:
    """How a category value is shown in a dropdown (the underlying value is unchanged)."""
    if feature == 'State':
        return CONDITION_NAMES.get(value, str(value))
    return str(value)


# Listings whose model field holds a dealer's ad copy (prices, phone numbers, "RARE!").
# Found by searching the data for $, !, *, phone numbers and sales words; listed one by
# one because the ad text has no consistent shape that a rule could strip safely.
AD_TEXT_MODELS = {
    'Q70 2015 INFINITI Q70 V6 4D SEDAN GREAT-DEAL 615-730-9991': 'Q70',
    'Wraith STARLIGHT- FACTORY TWO TONE-VOSSENST!': 'Wraith',
    'GT ($251,125 MSRP!) *ONLY 5400 MILES* *MSO PAINT COLOR*': 'GT',
    'Montero CENTER DIFF LOCK LOADED': 'Montero',
    'M2 6-SPEED MANUAL RARE 12K MI BMW M2 MANUAL RARE 6SPD': 'M2',
    'Aventador SVJ LP 770-4 SVJ Roadster! Bronze Zenas! RARE!': 'Aventador SVJ LP 770-4 Roadster',
    'GT COUPE! Electrochromic Roof Loaded! IPE Exhaust! $235k+MSRP!': 'GT',
    'F-250 LARIAT 4WD CREW CAB w/ $5655 IN OPTIONS!!!': 'F-250 Lariat 4WD Crew Cab',
    'Silver Seraph MSRP WAS OVER $220,000 BUY IT NOW FOR A FRACTION': 'Silver Seraph',
}


def display_model(model) -> str:
    """Model/trim text as shown to users: placeholder words removed, repeated words collapsed.

    The listings contain scraper artifacts such as "Revuelto NULL", "Testarossa .",
    "Huracan Sterrato Sterrato", "Veloster N N" and "AMG C 43 AMG C 43 4MATIC", and a few
    dealer ads (AD_TEXT_MODELS). Only the display changes; the raw text is still used for
    tagging and photo lookups.
    """
    if model in AD_TEXT_MODELS:
        return AD_TEXT_MODELS[model]
    words = [w for w in str(model).split() if w not in ('NULL', '.', '-', '\u2013', 'nan')]
    if not words:
        return str(model)
    # Remove a phrase that is immediately repeated ("A B A B" -> "A B"), longest first.
    changed = True
    while changed:
        changed = False
        for size in range(len(words) // 2, 0, -1):
            for start in range(len(words) - 2 * size + 1):
                if words[start:start + size] == words[start + size:start + 2 * size]:
                    del words[start + size:start + 2 * size]
                    changed = True
                    break
            if changed:
                break
    return ' '.join(words)


# Weight a dropdown gets once the user changes it. The defaults (0.13 per dropdown, often 0
# in a vibe) let price outrank an explicit choice: picking Diesel returned 1 diesel out
# of 5, and inside most vibes changing a dropdown often returned no matching car. At 0.5
# a mismatch costs as much as being 2.5 price standard deviations (about $150,000) off
# target at the default price weight. Measured on 10 single changes x 11 vibes, every
# result matched whenever the vibe had matching cars, and the median price gap barely moved.
PICK_BOOST = 0.5


def boosted_weight(current: float) -> float:
    """Weight for a dropdown the user just changed: raised to PICK_BOOST, never lowered."""
    return max(float(current), PICK_BOOST)


def linked_picks(changed: str, picks: dict, common: dict) -> dict:
    """Changes to make to the other dropdown so Fuel type and Engine don't contradict.

    Every EV's engine is "Electric". Without this, picking Fuel type = Electric while Engine
    still says 4-Cylinder ranks an EV (wrong engine) and a gas car (wrong fuel) as equally
    far off, and price and mileage then decide, so the results were all gas cars. `common`
    holds the fallback values (most common in the listings) for leaving Electric.
    """
    fuel, engine = picks['Fuel type'], picks['Engine']
    if changed == 'Fuel type':
        if fuel == 'Electric' and engine != 'Electric':
            return {'Engine': 'Electric'}
        if fuel != 'Electric' and engine == 'Electric':
            return {'Engine': common['Engine']}
    if changed == 'Engine':
        if engine == 'Electric' and fuel != 'Electric':
            return {'Fuel type': 'Electric'}
        if engine != 'Electric' and fuel == 'Electric':
            return {'Fuel type': common['Fuel type']}
    return {}


def display_engine(category, size) -> str:
    """'4-Cylinder, 2.5 L', 'Electric', or 'Unknown'."""
    try:
        size = float(size)
    except (TypeError, ValueError):
        size = float('nan')
    if size == size and category != 'Electric':  # size is not NaN
        return f"{category}, {size:.1f} L"
    return str(category)


def match_details(target: dict, car, weights: dict) -> list:
    """Plain-language comparison of one recommended car against what the user asked for.

    Only features the user gave a weight above 0 are listed, most important first, so
    the explanation matches what the ranking actually used. Replaces the old
    "Similarity Score" (1 - distance), which could go negative and had no meaning a
    user could check.
    """
    order = sorted((f for f in LABELS if weights.get(f, 0) > 0), key=lambda f: -weights[f])
    lines = []
    for f in order:
        want, have = target[f], car[f]
        if f == 'Price(USD)':
            diff = int(have) - int(want)
            lines.append(f"Price: right on your ${int(want):,} target" if diff == 0 else
                         f"Price: ${abs(diff):,} {'over' if diff > 0 else 'under'} your ${int(want):,} target")
        elif f == 'Mileage':
            diff = int(have) - int(want)
            lines.append(f"Odometer: right on your {int(want):,}-mile target" if diff == 0 else
                         f"Odometer: {abs(diff):,} miles {'more' if diff > 0 else 'fewer'} than your "
                         f"{int(want):,}-mile target")
        elif f == 'Year':
            diff = int(have) - int(want)
            plural = 's' if abs(diff) != 1 else ''
            lines.append(f"Model year: {int(have)}, same as your target" if diff == 0 else
                         f"Model year: {int(have)}, {abs(diff)} year{plural} "
                         f"{'newer' if diff > 0 else 'older'} than your {int(want)} target")
        elif str(have) == 'Unknown':
            lines.append(f"\u2754 {WEIGHT_LABELS[f]}: not listed, so it can't be confirmed as "
                         f"{display_value(f, want)}")
        else:
            shown = display_value(f, have)
            if str(have) == str(want):
                lines.append(f"\u2705 {WEIGHT_LABELS[f]}: {shown}")
            else:
                lines.append(f"\u274c {WEIGHT_LABELS[f]}: {shown} (you picked {display_value(f, want)})")
    return lines
