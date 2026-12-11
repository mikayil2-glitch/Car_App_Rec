# Car Recommendation System

A Streamlit app that recommends used and new cars from about 14,600 Cars.com listings.
Pick a vibe (Sport, Supercar, Old Money, Trail Rig, ...), set a price, odometer and
model year, and it shows the 5 closest listings with a photo of the same model year
and a plain-language comparison against what you asked for.

## Run it

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Tests (no network needed):

```bash
.venv/bin/python -m pytest -q
```

## How it works

**Ranking (`recommender.py`)** is a weighted nearest-neighbor search.
- Price, odometer and model year are standardized: one unit = one standard deviation.
- Condition, drivetrain, fuel, gearbox and engine are one-hot encoded and scaled so any
  two different values are exactly one unit apart. No category is "closer" to another
  just because of its spelling.
- Each feature is multiplied by its importance weight, on the listings and on your
  target alike, then listings are ranked by straight-line distance. A weight of 0 means
  the feature is ignored.
- Changing a dropdown raises its weight to at least 0.5 (`PICK_BOOST` in `controls.py`),
  so an explicit choice like Diesel isn't outranked by a slightly better price. Picking
  Electric for fuel or engine sets the other to Electric too.

**Vibes (`vibes.py`)** are rules over make, model/trim text, year, price, drivetrain,
gearbox, fuel and color. A vibe filters the listings first; the distance math then
ranks what's left. The data has no horsepower, handling or body-style columns, so tags
are estimates from names, and each rule's limits are documented in the code. Supercar
and hypercar follow the most common press definitions (sources in the code comments).

**Shortlist (`shortlist.py`, `app.py`)** keeps three things apart on every card:
- *Eligible*: hard rules applied before ranking. The vibe and the optional **price
  limit** (a hard maximum; a listing exactly at the limit qualifies). If nothing
  qualifies, the page keeps your selections and offers to raise or remove the limit or
  search all vibes.
- *Ranked on*: only the features with a weight above 0, heaviest first (✓ match,
  ✗ differs, ? not listed, ≈ distance from your price/odometer/year target).
- *Facts*: odometer, drivetrain and gearbox in a fixed order, a "vs #1" line with the
  differences from the top result, and the full spec list under Details.

The theme lives in `.streamlit/config.toml`. `CAR_APP_DATA` and `CAR_APP_PHOTOS` point
the app at other CSVs (used by the tests' labelled fixtures in `tests/fixtures/`).

**Photos (`photos.py`, `photo_index.csv`)** come from Wikimedia Commons and must
match the listing's make, model and model year (or the year next to it, labelled as
such). They are looked up offline by `scripts/build_photo_index.py`, because Wikimedia
rate-limits live lookups. Coverage: 67.5% of listings have an exact-year photo, 21.4%
an adjacent-year photo, and 11.1% none (the app says so rather than show the wrong car).

**Data cleaning at load (`listings.py`)** drops 329 exact duplicate listings and 3
impossible odometers (over 500,000 miles, e.g. a new 2024 Honda at 656,000 miles).

## Data

| File | What it is |
|---|---|
| `all_vehicle_data.csv` | Raw scrape (`CarsComScraper.ipynb`) |
| `pre_cleaned_data.csv` | Parsed listings, with the raw engine text |
| `final_data.csv` | Cleaned listings the app uses (`CleanDatasetForML.ipynb`) |
| `photo_index.csv` | One photo per (year, make, model), built by `scripts/build_photo_index.py` |

**Column fixes.** The notebook's `normalize_engine` labelled every engine
containing "2.5" as a 5-cylinder (671 listings, mostly 2.5 L four-cylinder Mazdas,
Subarus and Toyotas), missed the hyphenated "I-4"/"V-6" forms, and mixed sizes ("2L"),
layouts ("V6") and counts in one column. `scripts/fix_columns.py` rebuilds the
column from the raw text with `engine.py`: a cylinder count (3 to 16), Electric, Rotary,
or Unknown when the listing doesn't say, plus a separate `Engine size (L)` column. It
also rebuilds Transmission and Fuel type with `categories.py`: the notebook filed 711
"Automatic CVT" listings under Automatic but plain "CVT" under CVT, put "6-Speed M/T"
and dual-clutch gearboxes under Other, made "Premium Unleaded" a fuel of its own, and filed
112 listings with no stated fuel ("–", "Unspecified") under Other; they are now Unknown.
Unknown values stay in the data but are not offered as choices in the sidebar.
The notebook now calls the same `engine.py` and `categories.py` parsers, so regenerating
`final_data.csv` with it reproduces the committed file byte for byte, `Engine size (L)` included.

**Known limits.** 26.2% of listings match no vibe. Hypercar matches only 4 listings (the
SF90 stays a supercar), so the app says the list is complete and offers Supercar. 142
listings marked "new" have over 1,000 miles (possibly dealer demo cars); they stay "new",
since the data doesn't say whether a car was ever titled, and their cards carry a Check row.
`AppTestOnLocal.ipynb` is the original prototype; the saved model files it loaded
(`models/`, via joblib) were removed and remain in the git history.
