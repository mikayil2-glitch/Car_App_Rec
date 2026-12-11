import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from controls import (HELP, LABELS, PICK_BOOST, WEIGHT_HELP, WEIGHT_LABELS, boosted_weight,
                      display_engine, display_model, display_value, fit_picks, linked_picks, match_details,
                      price_options)
from listings import ID, load_listings
from recommender import CATEGORICAL, FEATURES, encode, fit_encoding, recommend
from shortlist import (condition_check, differences, driven_new, eligibility_note, eligible, is_unknown,
                       key_facts, rank_signals)
from vibes import ANY, VIBES, VIBES_BY_KEY, preset_values, tag_listings

st.set_page_config(page_title="Car Recommendation System", page_icon="🚗", layout="wide")

# Overridable so tests can run the app on small labelled fixtures.
DATA_FILE = Path(os.environ.get('CAR_APP_DATA', 'final_data.csv'))
PHOTO_INDEX = Path(os.environ.get('CAR_APP_PHOTOS', 'photo_index.csv'))
TOP_K = 5

# Layout the theme (.streamlit/config.toml) can't express: the card header, aligned
# fact columns and the ranking legend. Colors stay within the theme's palette.
st.markdown("""
<style>
.block-container {padding-top: 2.5rem; max-width: 1080px;}
h1 {font-size: 1.75rem !important; padding-bottom: 0.25rem !important;}
.sr-only {position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0);
          white-space: nowrap;}
.car-head {display: flex; align-items: baseline; gap: 0.75rem;}
.car-rank {flex: none; align-self: center; width: 1.7rem; height: 1.7rem; line-height: 1.7rem;
           border-radius: 50%; background: #2C3037; text-align: center; font-weight: 600;
           font-size: 0.85rem;}
.car-name {flex: 1 1 auto; min-width: 0; font-size: 1.15rem; font-weight: 600; line-height: 1.3;
           overflow-wrap: anywhere;}
.car-price {flex: none; font-size: 1.3rem; font-weight: 700; white-space: nowrap;
            font-variant-numeric: tabular-nums;}
.car-facts {display: grid; grid-template-columns: repeat(3, minmax(0, 11rem)); gap: 0.2rem 1rem;
            margin: 0.35rem 0 0 2.45rem; color: #BCC1C9; font-variant-numeric: tabular-nums;}
.car-row {margin: 0.55rem 0 0 2.45rem; font-size: 0.9rem; line-height: 1.55;}
.car-row .tag {color: #8D939D; font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em;
               text-transform: uppercase; margin-right: 0.5rem;}
.sig {display: inline-block; margin-right: 0.8rem;}
.sig .mark {font-weight: 700; margin-right: 0.2rem;}
.diff {white-space: nowrap;}
.sig.match .mark {color: #5FD38D;}
.sig.miss .mark {color: #FF7B7B;}
.sig.unverified .mark {color: #F2C14E;}
.sig.near .mark {color: #8D939D;}
.car-row.check .tag {color: #F2C14E;}
@media (max-width: 640px) {
  .car-facts {grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 0.2rem 0.6rem; margin-left: 0;}
  .car-row {margin-left: 0;}
  .car-name {font-size: 1.05rem;}
  .car-price {font-size: 1.15rem;}
}
</style>
""", unsafe_allow_html=True)


def most_common_stated(column):
    """Most common value, ignoring "Unknown" unless the column has nothing else."""
    values = column.astype(str)
    stated = values[~values.map(is_unknown)]
    return (stated if not stated.empty else values).mode()[0]


@st.cache_resource(show_spinner="Loading listings...")
def load_model(path, mtime):
    """Load, clean, encode and tag the listings once per server, not on every click.

    Streamlit reruns this whole script on every interaction; caching keeps that fast.
    `path` and `mtime` make the cache refresh when the CSV changes. Nothing here is mutated later.
    """
    data, dropped = load_listings(path)
    encoding = fit_encoding(data)  # standardized numerics + one-hot categories (recommender.py)
    return {
        'data': data,
        'dropped': dropped,
        'encoding': encoding,
        'X': encode(data, encoding),
        'tags': tag_listings(data),
        'most_common': {col: most_common_stated(data[col]) for col in CATEGORICAL},
    }


def retry_loading():
    load_model.clear()


try:
    model = load_model(str(DATA_FILE), DATA_FILE.stat().st_mtime)
except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
    st.title('Car Recommendation System')
    st.error(f"The listings couldn't be loaded from `{DATA_FILE}`.\n\n{error}")
    st.caption("Check that the file exists and has the expected columns, then try again.")
    st.button("Try again", type="primary", on_click=retry_loading, key='retry_load')
    st.stop()

data, encoding, X, tags = model['data'], model['encoding'], model['X'], model['tags']
most_common = model['most_common']
YEARS = (int(data['Year'].min()), int(data['Year'].max()))
PRICE_STOPS = price_options(data['Price(USD)'].max())
# "Unknown" marks a listing that doesn't state the value. It stays in the data and the
# encoding, but it is not something a buyer can ask for, so the dropdowns leave it out
# (unless a column has no stated values at all).
PICK_OPTIONS = {col: [c for c in encoding.categories[col] if not is_unknown(c)] or encoding.categories[col]
                for col in CATEGORICAL}


# ------------------------------------------------------------------ state and callbacks
def apply_vibe():
    """Load the chosen vibe's preset into every sidebar control (the price limit stays)."""
    picks, weights = preset_values(st.session_state['vibe'], most_common)
    picks = fit_picks(picks, YEARS, PRICE_STOPS, PICK_OPTIONS, most_common)
    for feature, value in picks.items():
        st.session_state[f'pick_{feature}'] = value
    for feature, value in weights.items():
        st.session_state[f'w_{feature}'] = value


def clear_vibe():
    st.session_state['vibe'] = ANY
    apply_vibe()


def search_all_vibes():
    """Recovery from an empty shortlist: drop the vibe but keep every other selection."""
    st.session_state['vibe'] = ANY


# A vibe with fewer listings than a full shortlist points to its nearest neighbour.
RELATED_VIBE = {'hyper': 'super'}


def switch_vibe(key):
    st.session_state['vibe'] = key
    apply_vibe()


def set_price_limit(value):
    st.session_state['max_price'] = value


def on_pick_change(changed):
    """A changed dropdown gets more weight, and Fuel type and Engine are kept consistent."""
    st.session_state[f'w_{changed}'] = boosted_weight(st.session_state[f'w_{changed}'])
    picks = {col: st.session_state[f'pick_{col}'] for col in ('Fuel type', 'Engine')}
    for feature, value in linked_picks(changed, picks, most_common).items():
        st.session_state[f'pick_{feature}'] = value


if 'vibe' not in st.session_state:
    st.session_state['vibe'] = ANY
    apply_vibe()
if 'max_price' not in st.session_state:
    st.session_state['max_price'] = None


# ------------------------------------------------------------------ header and vibe picker
def vibe_label(key):
    selected = '✓ ' if st.session_state.get('vibe') == key else ''
    if key == ANY:
        return f"{selected}🚗 Any vibe"
    vibe = VIBES_BY_KEY[key]
    return f"{selected}{vibe.emoji} {vibe.name}"


st.title('Car Recommendation System')
st.pills("What's your vibe?", [ANY] + [v.key for v in VIBES], format_func=vibe_label,
         key='vibe', required=True, on_change=apply_vibe,
         help="Pick a vibe to load a preset. You can still fine-tune everything in the sidebar.")

vibe_key = st.session_state['vibe']
vibe = None if vibe_key == ANY else VIBES_BY_KEY[vibe_key]
if vibe is None:
    st.caption("Searching every vibe. Pick one above to shop by style.")
else:
    with st.container(horizontal=True, vertical_alignment='center'):
        st.markdown(f"**Selected: {vibe.emoji} {vibe.name}** — _{vibe.tagline}_")
        st.button("Back to any vibe", type='tertiary', on_click=clear_vibe, key='clear_vibe')
    st.caption(vibe.why)


# ------------------------------------------------------------------ sidebar
st.sidebar.header('Your preferences')


def get_user_input():
    max_price = st.sidebar.number_input(
        'Price limit (hard maximum, $)', min_value=0, step=500, key='max_price',
        placeholder='No limit',
        help="Listings above this price are never shown, whatever else matches. "
             "Leave it empty for no limit.")

    user_data = {}
    for col in CATEGORICAL:
        user_data[col] = st.sidebar.selectbox(
            LABELS[col],
            options=PICK_OPTIONS[col],
            format_func=lambda value, col=col: display_value(col, value),
            key=f'pick_{col}',
            help=HELP[col],
            on_change=on_pick_change,
            args=(col,),
        )

    user_data['Mileage'] = st.sidebar.slider(LABELS['Mileage'], min_value=0, max_value=500000, step=1000,
                                             key='pick_Mileage', help=HELP['Mileage'])
    user_data['Year'] = st.sidebar.slider(LABELS['Year'], min_value=YEARS[0], max_value=YEARS[1], step=1,
                                          key='pick_Year', help=HELP['Year'])
    user_data['Price(USD)'] = st.sidebar.select_slider(
        LABELS['Price(USD)'],
        options=PRICE_STOPS,
        format_func=lambda p: f"${p:,}",
        key='pick_Price(USD)',
        help=HELP['Price(USD)'],
    )

    weights = {}
    with st.sidebar.expander("Advanced: tune it yourself"):
        st.caption("How much each feature matters when ranking. 0 = doesn't matter at all. "
                   f"Changing a dropdown above raises its weight to at least {PICK_BOOST} "
                   "so the results follow your choice.")
        for feature in ['Price(USD)', 'Mileage', 'Year', 'Drivetrain', 'Transmission', 'Fuel type',
                        'Engine', 'State']:
            weights[feature] = st.slider(WEIGHT_LABELS[feature], 0.0, 1.0,
                                         key=f'w_{feature}', help=WEIGHT_HELP[feature])

    return pd.DataFrame([user_data])[FEATURES], weights, max_price


df_user_input, weights, max_price = get_user_input()
target = df_user_input.iloc[0].to_dict()

# Eligibility first (vibe tag, price limit), then ranking among what's left.
candidates, steps = eligible(data['Price(USD)'],
                             vibe_mask=None if vibe is None else tags[vibe_key].to_numpy(),
                             vibe_name=None if vibe is None else vibe.name, max_price=max_price)
indices, distances = recommend(X, encode(df_user_input, encoding)[0], encoding, weights, k=TOP_K,
                               candidates=candidates)
recommended_cars = data.iloc[indices]


# ------------------------------------------------------------------ photos
# Year-matched photos from Wikimedia Commons, looked up offline by
# scripts/build_photo_index.py (Wikimedia rate-limits live lookups). No network here.
@st.cache_data(show_spinner=False)
def load_photo_index(path, mtime):
    index = pd.read_csv(path, dtype=str, keep_default_na=False)  # 'True'/'False'/'' stay text
    return {(int(r['Year']), r['Make'], r['Model']): r for r in index.to_dict('records')}


photo_index = load_photo_index(str(PHOTO_INDEX), PHOTO_INDEX.stat().st_mtime) if PHOTO_INDEX.exists() else None


def show_photo(make, model, year):
    if photo_index is None:
        st.caption("Photos unavailable: photo_index.csv hasn't been built "
                   "(run `python scripts/build_photo_index.py`).")
        return
    entry = photo_index.get((int(year), make, str(model)))
    if entry is None:
        st.caption("No photo: this listing isn't in the photo index "
                   "(rebuild it with `python scripts/build_photo_index.py` after changing the data).")
        return
    if not entry['image_url']:
        st.caption(f"No photo of a {year} {make} {display_model(model)} available. "
                   "We only show photos of the right model year, never a different generation.")
        return
    st.image(entry['image_url'], width="stretch")
    note = "" if entry['exact'] == 'True' else f" Closest model year found: **{entry['photo_year']}**."
    st.caption(f"Photo: [{entry['title']}]({entry['page_url']}), Wikimedia Commons. "
               f"Same model, not the listed car.{note}")


# ------------------------------------------------------------------ result cards
MARKS = {'match': ('✓', 'matches'), 'miss': ('✗', 'differs'), 'unverified': ('?', 'unverified'),
         'near': ('≈', 'compared')}


def esc(text):
    return html.escape(str(text))


def card_html(rank, car, signals, compared):
    name = f"{car['Year']} {car['Make']} {display_model(car['Model'])}"
    facts = ''.join(f'<span>{esc(f)}</span>' for f in key_facts(car))
    rows = []
    check = condition_check(car)
    if check:
        rows.append(f'<div class="car-row check"><span class="tag">Check</span>{esc(check)}</div>')
    note = eligibility_note(car, vibe, max_price)
    if note:
        rows.append(f'<div class="car-row"><span class="tag">Eligible</span>{esc(note)}</div>')
    if signals:
        chips = ''.join(
            f'<span class="sig {status}"><span class="mark" aria-hidden="true">{MARKS[status][0]}</span>'
            f'<span class="sr-only">{MARKS[status][1]}: </span>{esc(text)}</span>'
            for status, text in signals)
        rows.append(f'<div class="car-row"><span class="tag">Ranked on</span>{chips}</div>')
    if compared is not None:
        parts = ' · '.join(f'<span class="diff">{esc(c)}</span>' for c in compared)
        rows.append(f'<div class="car-row"><span class="tag">vs #1</span>'
                    f'{parts or "same price, odometer and specs"}</div>')
    return (f'<div class="car-head"><span class="car-rank"><span class="sr-only">Recommendation </span>{rank}</span>'
            f'<span class="car-name">{esc(name)}</span>'
            f'<span class="car-price">${int(car["Price(USD)"]):,}</span></div>'
            f'<div class="car-facts">{facts}</div>' + ''.join(rows))


def show_details(car):
    car_vibes = [VIBES_BY_KEY[k] for k, on in tags.loc[car.name].items() if on]
    photo_col, info_col = st.columns([1, 2])
    with photo_col:
        show_photo(car['Make'], car['Model'], car['Year'])
    with info_col:
        if car_vibes:
            with st.container(horizontal=True):
                for v in car_vibes:
                    st.badge(f"{v.emoji} {v.name}", color='blue' if v.key == vibe_key else 'gray',
                             help="Estimated from the model/trim name and listing details, not "
                                  "from measured specs like horsepower.")
        specs = [
            ('Model year', car['Year']),
            ('Odometer', f"{int(car['Mileage']):,} miles"),
            ('Condition', display_value('State', car['State'])
             + (f" (as listed; {int(car['Mileage']):,} miles is unusual for a new car)"
                if driven_new(car) else '')),
            ('Engine', display_engine(car['Engine'], car['Engine size (L)'])),
            ('Drivetrain', car['Drivetrain']),
            ('Gearbox', car['Transmission']),
            ('Fuel', car['Fuel type']),
            ('Exterior color', car['Exterior color']),
            ('Interior color', car.get('Interior color', 'Not listed')),
        ]
        st.markdown('\n'.join(f"- **{label}:** {'Not listed' if is_unknown(value) else esc(value)}"
                               for label, value in specs))
        reasons = match_details(target, car, weights)
        if reasons:
            st.markdown("**Against what you asked for:**\n" + "\n".join(f"- {line}" for line in reasons))
        # IDs count data rows from 0; a spreadsheet adds a header row and counts from 1.
        st.caption(f"Listing ID {int(car[ID])} (line {int(car[ID]) + 2:,} of {DATA_FILE.name} "
                   "in a spreadsheet).")


def show_empty_state():
    st.subheader('No cars match your limits')
    st.write("Your selections are unchanged. "
             + " → ".join(f"{n:,} {desc}" for desc, n in steps) + ".")
    with st.container(horizontal=True):
        if max_price is not None:
            in_vibe = data['Price(USD)'] if vibe is None else data.loc[tags[vibe_key], 'Price(USD)']
            if not in_vibe.empty:
                cheapest = int(in_vibe.min())
                st.button(f"Raise price limit to ${cheapest:,}", type='primary', key='raise_limit',
                          on_click=set_price_limit, args=(cheapest,))
            st.button("Remove price limit", key='remove_limit', on_click=set_price_limit, args=(None,))
        if vibe is not None:
            st.button("Search all vibes", key='all_vibes', on_click=search_all_vibes)


count = len(recommended_cars)
if count == 0:
    show_empty_state()
else:
    st.subheader(f"{count} recommended car{'s' if count != 1 else ''}")
    vibe_total = steps[1][1] if vibe is not None else None
    # Only when the vibe itself is the reason for a short list (not the price limit).
    if vibe_total is not None and count == vibe_total < TOP_K:
        with st.container(horizontal=True, vertical_alignment='center'):
            st.info(f"Only {vibe_total} listing{'s' if vibe_total != 1 else ''} in this inventory "
                    f"{'match' if vibe_total != 1 else 'matches'} {vibe.name}, so this is the whole "
                    "list, not a cut-off.", icon=':material/info:')
            related = VIBES_BY_KEY.get(RELATED_VIBE.get(vibe_key, ''))
            if related is not None:
                st.button(f"Browse {related.emoji} {related.name} instead", key='related_vibe',
                          on_click=switch_vibe, args=(related.key,))
    funnel = " → ".join(f"{n:,} {desc}" for desc, n in steps)
    st.caption(f"Ranked from {steps[-1][1]:,} eligible listings ({funnel})." if len(steps) > 1 else
               f"Ranked from all {steps[0][1]:,} listings; no vibe or price limit set.")
    first = recommended_cars.iloc[0]
    for rank, (idx, car) in enumerate(recommended_cars.iterrows(), start=1):
        with st.container(border=True, key=f"car_{int(car[ID])}"):
            st.markdown(card_html(rank, car, rank_signals(target, car, weights),
                                  None if rank == 1 else differences(first, car)),
                        unsafe_allow_html=True)
            with st.expander(f"Details: {car['Year']} {car['Make']} {display_model(car['Model'])}",
                             key=f"details_{int(car[ID])}"):
                show_details(car)

    with st.expander("Compare side by side", key='compare_table'):
        # Price before the name so it stays on screen on a phone, where the table scrolls sideways.
        table = pd.DataFrame({
            '#': range(1, count + 1),
            'Price': recommended_cars['Price(USD)'].to_numpy(),
            'Car': [f"{c['Year']} {c['Make']} {display_model(c['Model'])}" for _, c in recommended_cars.iterrows()],
            'Odometer': recommended_cars['Mileage'].to_numpy(),
            'Drivetrain': recommended_cars['Drivetrain'].to_numpy(),
            'Gearbox': recommended_cars['Transmission'].to_numpy(),
            'Engine': [display_engine(c['Engine'], c['Engine size (L)']) for _, c in recommended_cars.iterrows()],
            'Fuel': recommended_cars['Fuel type'].to_numpy(),
            'Condition': [display_value('State', s) for s in recommended_cars['State']],
            'Listing ID': recommended_cars[ID].to_numpy(),
        })
        st.dataframe(table, hide_index=True, key='compare_df', column_config={
            'Price': st.column_config.NumberColumn(format='dollar'),
            'Odometer': st.column_config.NumberColumn(format='localized'),
            'Listing ID': st.column_config.NumberColumn(format='plain'),
        })

dropped = {reason: n for reason, n in model['dropped'].items() if n}
note = f"Inventory: {len(data):,} listings."
if dropped:
    note += " Left out as data errors: " + ", ".join(f"{n:,} {reason}" for reason, n in dropped.items()) + "."
st.caption(note)
