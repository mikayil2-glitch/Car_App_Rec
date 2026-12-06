import streamlit as st
import pandas as pd
import warnings

from controls import price_options
from photos import find_photo
from recommender import CATEGORICAL, DEFAULT_WEIGHTS, FEATURES, encode, fit_encoding, recommend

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

# Streamlit User Inputs for Car Details
st.title('Car Recommendation System 🚗')
st.sidebar.header('Select Your Preferences')

def get_user_input():
    user_data = {}
    for col in CATEGORICAL:
        user_data[col] = st.sidebar.selectbox(
            f"Select {col}",
            options=encoding.categories[col],
            index=0,
            help=f"Choose the desired {col.lower()} of the car."
        )

    # Interactive sliders for numerical features
    user_data['Mileage'] = st.sidebar.slider("Enter Mileage (in miles)", min_value=0, max_value=500000, value=10000, step=1000, help="Adjust mileage to get a car close to your requirement.")
    user_data['Year'] = st.sidebar.slider("Enter Year", min_value=1920, max_value=2025, value=2020, step=1, help="Adjust the year of the car.")
    user_data['Price(USD)'] = st.sidebar.select_slider(
        "Enter Price (in USD)",
        options=price_options(data['Price(USD)'].max()),
        value=20000,
        format_func=lambda p: f"${p:,}",
        help="Target price: recommendations are cars near this price, not a hard maximum.",
    )

    # Allow user to rate the importance of each feature
    weights = dict(DEFAULT_WEIGHTS)
    st.sidebar.subheader("Rate the importance of each feature:")
    weights['Fuel type'] = st.sidebar.slider("Fuel Type Weight", 0.0, 1.0, weights['Fuel type'], help="Rate how important the fuel type is.")
    weights['Engine'] = st.sidebar.slider("Engine Weight", 0.0, 1.0, weights['Engine'], help="Rate how important the engine type is.")
    weights['Transmission'] = st.sidebar.slider("Transmission Weight", 0.0, 1.0, weights['Transmission'], help="Rate how important the transmission is.")
    weights['Drivetrain'] = st.sidebar.slider("Drivetrain Weight", 0.0, 1.0, weights['Drivetrain'], help="Rate how important the drivetrain is.")
    weights['Mileage'] = st.sidebar.slider("Mileage Weight", 0.0, 1.0, weights['Mileage'], help="Rate how important the mileage is.")
    weights['Year'] = st.sidebar.slider("Year Weight", 0.0, 1.0, weights['Year'], help="Rate how important the car's year is.")
    weights['Price(USD)'] = st.sidebar.slider("Price Weight", 0.0, 1.0, weights['Price(USD)'], help="Rate how important the car price is.")
    weights['State'] = st.sidebar.slider("State Weight", 0.0, 1.0, weights['State'], help="Rate how important the car's location is.")

    return pd.DataFrame([user_data])[FEATURES], weights

# Get User Input
df_user_input, weights = get_user_input()

# Find Similar Cars: weights are applied to the listings and the query alike
indices, distances = recommend(X, encode(df_user_input, encoding)[0], encoding, weights, k=5)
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

# Check if there are any recommended cars
if recommended_cars.empty:
    st.error('No recommendations found within the specified threshold. Please adjust your preferences and try again.')
else:
    # Display Recommendations with enhanced visuals
    st.subheader('Top 5 Recommended Cars:')
    for idx, row in recommended_cars.iterrows():
        with st.expander(f"{row['Make']} {row['Model']} - ${row['Price(USD)']:,.2f}"):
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
