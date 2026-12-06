import streamlit as st
import pandas as pd
import warnings

from controls import price_options
from photos import find_photo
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
    picks, weights = preset_values(st.session_state['vibe'], encoding.categories)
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
            f"Select {col}",
            options=encoding.categories[col],
            key=f'pick_{col}',
            help=f"Choose the desired {col.lower()} of the car."
        )

    # Interactive sliders for numerical features
    user_data['Mileage'] = st.sidebar.slider("Enter Mileage (in miles)", min_value=0, max_value=500000, step=1000, key='pick_Mileage', help="Adjust mileage to get a car close to your requirement.")
    user_data['Year'] = st.sidebar.slider("Enter Year", min_value=1920, max_value=2025, step=1, key='pick_Year', help="Adjust the year of the car.")
    user_data['Price(USD)'] = st.sidebar.select_slider(
        "Enter Price (in USD)",
        options=price_options(data['Price(USD)'].max()),
        format_func=lambda p: f"${p:,}",
        key='pick_Price(USD)',
        help="Target price: recommendations are cars near this price, not a hard maximum.",
    )

    # Allow user to rate the importance of each feature
    weights = {}
    with st.sidebar.expander("Advanced: tune it yourself"):
        st.caption("How much each feature matters. 0 = doesn't matter at all.")
        weights['Fuel type'] = st.slider("Fuel Type Weight", 0.0, 1.0, key='w_Fuel type', help="Rate how important the fuel type is.")
        weights['Engine'] = st.slider("Engine Weight", 0.0, 1.0, key='w_Engine', help="Rate how important the engine type is.")
        weights['Transmission'] = st.slider("Transmission Weight", 0.0, 1.0, key='w_Transmission', help="Rate how important the transmission is.")
        weights['Drivetrain'] = st.slider("Drivetrain Weight", 0.0, 1.0, key='w_Drivetrain', help="Rate how important the drivetrain is.")
        weights['Mileage'] = st.slider("Mileage Weight", 0.0, 1.0, key='w_Mileage', help="Rate how important the mileage is.")
        weights['Year'] = st.slider("Year Weight", 0.0, 1.0, key='w_Year', help="Rate how important the car's year is.")
        weights['Price(USD)'] = st.slider("Price Weight", 0.0, 1.0, key='w_Price(USD)', help="Rate how important the car price is.")
        weights['State'] = st.slider("State Weight", 0.0, 1.0, key='w_State', help="Rate how important the car's location is.")

    return pd.DataFrame([user_data])[FEATURES], weights

# Get User Input
df_user_input, weights = get_user_input()

# Find Similar Cars: weights are applied to the listings and the query alike;
# with a vibe chosen, only listings carrying that vibe's tag are candidates.
indices, distances = recommend(X, encode(df_user_input, encoding)[0], encoding, weights, k=5,
                               candidates=candidates)
recommended_cars = data.iloc[indices].copy()
recommended_cars['Similarity'] = 1 - distances  # Similarity score (1 - distance)

# Representative model photos from Wikipedia, looked up once per make/model per day.
# A failed lookup raises, so st.cache_data does not cache it and the next run retries.
@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def cached_photo(make, model):
    return find_photo(make, model)

def show_photo(make, model):
    try:
        photo = cached_photo(make, model)
    except Exception:
        st.caption("Photo couldn't be loaded right now.")
        return
    if photo is None:
        st.caption("No photo found for this model.")
        return
    st.image(photo.image_url, width="stretch")
    st.caption(f"Representative photo of the [{photo.page_title}]({photo.page_url}) "
               "from Wikipedia; not the listed car.")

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
                show_photo(row['Make'], row['Model'])
            with info_col:
                st.write(f"Year: {row['Year']}")
                st.write(f"Mileage: {int(row['Mileage']):,} miles")
                st.write(f"Engine: {row['Engine']}")
                st.write(f"Drivetrain: {row['Drivetrain']}")
                st.write(f"Transmission: {row['Transmission']}")
                st.write(f"Fuel Type: {row['Fuel type']}")
                st.write(f"Similarity Score: {row['Similarity']:.2f}")

    # Button to expand all details about recommended cars
    if st.button('Show Full Details'):
        st.write(recommended_cars.reset_index(drop=True))
