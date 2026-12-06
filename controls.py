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
