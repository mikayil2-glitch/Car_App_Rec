import streamlit as st
import pandas as pd
import warnings
from pathlib import Path

from controls import HELP, LABELS, WEIGHT_HELP, WEIGHT_LABELS, display_value, price_options
from recommender import CATEGORICAL, FEATURES, encode, fit_encoding, recommend
from vibes import ANY, VIBES, VIBES_BY_KEY, preset_values, tag_listings

# Ignore warnings
warnings.filterwarnings('ignore')

# Set page config with a new background and title
st.set_page_config(page_title="Car Recommendation System", page_icon="🚗", layout="wide")

# Loading the Data
file_path = 'final_data.csv'
data = pd.read_csv(file_path)

# Encode listings: standardized numerics + one-hot categories (see recommender.py)
encoding = fit_encoding(data)
X = encode(data, encoding)
tags = tag_listings(data)
most_common = {col: data[col].astype(str).mode()[0] for col in CATEGORICAL}

BADGE_HELP = ("Estimated from the model/trim name and listing details (make, price, drivetrain, "
              "gearbox, engine, color), not from measured specs like horsepower or handling.")


# ------------------------------------------------------------------ vibe picker
def vibe_label(key):
    if key == ANY:
        return "🚗 Any vibe"
    vibe = VIBES_BY_KEY[key]
    return f"{vibe.emoji} {vibe.name}"


def apply_vibe():
    """Load the chosen vibe's preset into every sidebar control."""
    picks, weights = preset_values(st.session_state['vibe'], most_common)
    for feature, value in picks.items():
        st.session_state[f'pick_{feature}'] = value
    for feature, value in weights.items():
        st.session_state[f'w_{feature}'] = value


if 'vibe' not in st.session_state:
    st.session_state['vibe'] = ANY
    apply_vibe()

st.title('Car Recommendation System 🚗')
st.pills("What's your vibe?", [ANY] + [v.key for v in VIBES], format_func=vibe_label,
         key='vibe', required=True, on_change=apply_vibe,
         help="Pick a vibe to load a preset. You can still fine-tune everything in the sidebar.")

vibe_key = st.session_state['vibe']
if vibe_key == ANY:
    candidates = None
    st.caption("Searching all listings. Pick a vibe above to shop by style.")
else:
    vibe = VIBES_BY_KEY[vibe_key]
    candidates = tags[vibe_key].to_numpy()
    st.markdown(f"**{vibe.emoji} {vibe.name}: _{vibe.tagline}_**")
    st.caption(f"{vibe.why} {int(candidates.sum()):,} listings match this vibe.")

# ------------------------------------------------------------------ sidebar
st.sidebar.header('Select Your Preferences')

def get_user_input():
    user_data = {}
    for col in CATEGORICAL:
        user_data[col] = st.sidebar.selectbox(
            LABELS[col],
            options=encoding.categories[col],
            format_func=lambda value, col=col: display_value(col, value),
            key=f'pick_{col}',
            help=HELP[col],
        )

    # Interactive sliders for numerical features
    user_data['Mileage'] = st.sidebar.slider(LABELS['Mileage'], min_value=0, max_value=500000, step=1000,
                                             key='pick_Mileage', help=HELP['Mileage'])
    user_data['Year'] = st.sidebar.slider(LABELS['Year'], min_value=1920, max_value=2025, step=1,
                                          key='pick_Year', help=HELP['Year'])
    user_data['Price(USD)'] = st.sidebar.select_slider(
        LABELS['Price(USD)'],
        options=price_options(data['Price(USD)'].max()),
        format_func=lambda p: f"${p:,}",
        key='pick_Price(USD)',
        help=HELP['Price(USD)'],
    )

    # Allow user to rate the importance of each feature
    weights = {}
    with st.sidebar.expander("Advanced: tune it yourself"):
        st.caption("How much each feature matters when ranking. 0 = doesn't matter at all.")
        for feature in ['Price(USD)', 'Mileage', 'Year', 'Drivetrain', 'Transmission', 'Fuel type',
                        'Engine', 'State']:
            weights[feature] = st.slider(WEIGHT_LABELS[feature], 0.0, 1.0,
                                         key=f'w_{feature}', help=WEIGHT_HELP[feature])

    return pd.DataFrame([user_data])[FEATURES], weights

# Get User Input
df_user_input, weights = get_user_input()

# Find Similar Cars: weights are applied to the listings and the query alike;
# with a vibe chosen, only listings carrying that vibe's tag are candidates.
indices, distances = recommend(X, encode(df_user_input, encoding)[0], encoding, weights, k=5,
                               candidates=candidates)
recommended_cars = data.iloc[indices].copy()
recommended_cars['Similarity'] = 1 - distances  # Similarity score (1 - distance)

# Year-matched photos from Wikimedia Commons, looked up offline by
# scripts/build_photo_index.py (Wikimedia rate-limits live lookups). No network here.
PHOTO_INDEX = Path('photo_index.csv')

@st.cache_data(show_spinner=False)
def load_photo_index(mtime):
    index = pd.read_csv(PHOTO_INDEX, dtype=str, keep_default_na=False)  # 'True'/'False'/'' stay text
    return {(int(r['Year']), r['Make'], r['Model']): r for r in index.to_dict('records')}

photo_index = load_photo_index(PHOTO_INDEX.stat().st_mtime) if PHOTO_INDEX.exists() else None

def show_photo(make, model, year):
    if photo_index is None:
        st.caption("Photos unavailable: photo_index.csv hasn't been built "
                   "(run `python scripts/build_photo_index.py`).")
        return
    entry = photo_index.get((int(year), make, str(model)))
    if entry is None:
        st.caption("This listing isn't in the photo index; rebuild it after changing the data.")
        return
    if not entry['image_url']:
        st.caption(f"No photo of a {year} {make} {model} available. "
                   "We only show photos of the right model year, never a different generation.")
        return
    st.image(entry['image_url'], width="stretch")
    note = "" if entry['exact'] == 'True' else f" Closest model year found: **{entry['photo_year']}**."
    st.caption(f"Photo: [{entry['title']}]({entry['page_url']}), Wikimedia Commons. "
               f"Same model, not the listed car.{note}")

def vibes_of(index):
    return [VIBES_BY_KEY[k] for k, on in tags.loc[index].items() if on]

# Check if there are any recommended cars
if recommended_cars.empty:
    st.error('No recommendations found within the specified threshold. Please adjust your preferences and try again.')
else:
    # Display Recommendations with enhanced visuals
    st.subheader('Top 5 Recommended Cars:')
    for idx, row in recommended_cars.iterrows():
        car_vibes = vibes_of(idx)
        emojis = ''.join(v.emoji for v in car_vibes)
        with st.expander(f"{emojis} {row['Make']} {row['Model']} - ${row['Price(USD)']:,.2f}".strip()):
            if car_vibes:
                with st.container(horizontal=True):
                    for v in car_vibes:
                        st.badge(f"{v.emoji} {v.name}", color='violet' if v.key == vibe_key else 'gray',
                                 help=BADGE_HELP)
            photo_col, info_col = st.columns([1, 2])
            with photo_col:
                show_photo(row['Make'], row['Model'], row['Year'])
            with info_col:
                st.write(f"Model year: {row['Year']}")
                st.write(f"Odometer: {int(row['Mileage']):,} miles")
                st.write(f"Condition: {display_value('State', row['State'])}")
                st.write(f"Engine: {row['Engine']}")
                st.write(f"Drivetrain: {row['Drivetrain']}")
                st.write(f"Gearbox: {row['Transmission']}")
                st.write(f"Fuel: {row['Fuel type']}")
                st.write(f"Similarity Score: {row['Similarity']:.2f}")

    # Button to expand all details about recommended cars
    if st.button('Show Full Details'):
        st.write(recommended_cars.reset_index(drop=True))
