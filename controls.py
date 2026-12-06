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
                    "efficient. Manual is a stick shift with a clutch pedal; you shift yourself.",
    'Engine': "Engine size in liters (bigger usually means more power and more fuel used) or "
              "cylinder layout (V6, V8...). Listings report this inconsistently.",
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


def display_value(feature: str, value) -> str:
    """How a category value is shown in a dropdown (the underlying value is unchanged)."""
    if feature == 'State':
        return CONDITION_NAMES.get(value, str(value))
    return str(value)
