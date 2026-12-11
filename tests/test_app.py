"""End-to-end checks that run app.py headlessly with Streamlit's AppTest."""
import re
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / 'app.py')
FIXTURE = ROOT / 'tests' / 'fixtures' / 'missing_attributes.csv'

# Baseline recorded before the redesign (main @ 904fbc2) for the default request: Any vibe,
# Used / AWD / Gasoline / Automatic / 4-Cylinder, 10,000 mi, 2020, $20,000 target.
# IDs are 0-based data rows of final_data.csv.
BASELINE_ANY = [1561, 13380, 3570, 6468, 7878]
BASELINE_DAILY = [13402, 11698, 11404, 12578, 13090]


def start(monkeypatch, data=None, photos=None):
    monkeypatch.chdir(ROOT)  # the app reads its CSVs from the working directory
    if data is not None:
        monkeypatch.setenv('CAR_APP_DATA', str(data))
    if photos is not None:
        monkeypatch.setenv('CAR_APP_PHOTOS', str(photos))
    return AppTest.from_file(APP, default_timeout=60).run()


@pytest.fixture
def app(monkeypatch):
    at = start(monkeypatch)
    assert not at.exception
    return at


def listing_ids(at):
    """IDs of the result cards, in display order (from each card's details caption)."""
    return [int(m.group(1)) for c in at.caption if (m := re.match(r'Listing ID (\d+)', c.value))]


def spec(at, label):
    """One spec ("Fuel", "Gearbox", ...) from each card's details list, in display order."""
    values = []
    for e in at.expander:
        if e.label.startswith('Details:'):
            text = next(m.value for m in e.markdown if f'**{label}:**' in m.value)
            values.append(re.search(rf'\*\*{label}:\*\* (.+)', text).group(1))
    return values


def prices(at):
    return [int(m.group(1).replace(',', '')) for md in at.markdown
            if (m := re.search(r'class="car-price">\$([\d,]+)<', md.value))]


def test_baseline_order_is_unchanged(app):
    assert listing_ids(app) == BASELINE_ANY
    app.button_group(key='vibe').set_value('daily').run()
    assert listing_ids(app) == BASELINE_DAILY


def test_vibe_updates_and_any_vibe_restores_the_shortlist(app):
    app.button_group(key='vibe').set_value('sport').run()
    sport = listing_ids(app)
    assert sport and sport != BASELINE_ANY
    app.button(key='clear_vibe').click().run()
    assert app.session_state['vibe'] == 'any'
    assert listing_ids(app) == BASELINE_ANY


def test_price_limit_is_applied_before_the_top_five_cutoff(app):
    # The Tiguan (1561) costs exactly $22,444; baseline #2-#5 all cost more.
    app.number_input(key='max_price').set_value(22_444).run()
    ids = listing_ids(app)
    assert ids[0] == 1561 and len(ids) == 5  # 4 cheaper cars were pulled in to fill the list
    assert max(prices(app)) <= 22_444
    app.number_input(key='max_price').set_value(22_443).run()
    ids = listing_ids(app)
    assert 1561 not in ids and len(ids) == 5 and max(prices(app)) <= 22_443


def test_fewer_than_five_matches_shows_the_real_count(app):
    app.button_group(key='vibe').set_value('hyper').run()  # only 4 hypercars in the data
    assert len(listing_ids(app)) == 4
    assert [s.value for s in app.subheader] == ['4 recommended cars']


def test_zero_matches_keeps_selections_and_offers_fixes(app):
    app.button_group(key='vibe').set_value('super').run()
    picks = {k: app.session_state[k] for k in ('pick_Price(USD)', 'pick_Year', 'pick_Drivetrain')}
    app.number_input(key='max_price').set_value(20_000).run()
    assert listing_ids(app) == []
    assert [s.value for s in app.subheader] == ['No cars match your limits']
    assert {k: app.session_state[k] for k in picks} == picks and app.session_state['vibe'] == 'super'
    raise_button = app.button(key='raise_limit')
    assert raise_button.label.startswith('Raise price limit to $')
    raise_button.click().run()
    assert len(listing_ids(app)) >= 1 and not app.exception
    # "Search all vibes" drops only the vibe.
    app.number_input(key='max_price').set_value(20_000).run()
    app.button(key='all_vibes').click().run()
    assert app.session_state['vibe'] == 'any' and app.session_state['max_price'] == 20_000
    assert {k: app.session_state[k] for k in picks} == picks
    assert max(prices(app)) <= 20_000


def test_missing_attributes_render_as_unverified(monkeypatch):
    at = start(monkeypatch, data=FIXTURE, photos=ROOT / 'tests' / 'fixtures' / 'no_such_index.csv')
    assert not at.exception
    cards = [m.value for m in at.markdown if 'class="car-head"' in m.value]
    camry = next(c for c in cards if 'Camry' in c)
    assert 'Drivetrain not listed' in camry and 'Gearbox not listed' in camry
    assert 'class="sig unverified"' in camry  # unknown gearbox/drivetrain is not called a match
    assert 'Very Long Trim Name' in camry
    assert any('Photos unavailable' in c.value for c in at.caption)
    camry_specs = next(m.value for e in at.expander if 'Camry' in e.label for m in e.markdown if '**Gearbox:**' in m.value)
    assert '**Gearbox:** Not listed' in camry_specs and '**Interior color:** Not listed' in camry_specs
    assert 'nan' not in camry_specs


def test_load_failure_has_its_own_message_and_retry(monkeypatch, tmp_path):
    at = start(monkeypatch, data=tmp_path / 'missing.csv')
    assert not at.exception
    assert "couldn't be loaded" in at.error[0].value
    assert at.button(key='retry_load').label == 'Try again'
    assert not at.subheader  # no shortlist on a failed load


def test_picking_electric_returns_electric_cars(app):
    # Regression: Engine stayed on 4-Cylinder, so all five results were gas cars.
    app.selectbox(key='pick_Fuel type').set_value('Electric').run()
    assert app.session_state['pick_Engine'] == 'Electric'
    assert spec(app, 'Fuel') == ['Electric'] * 5


def test_leaving_electric_resets_the_engine(app):
    app.selectbox(key='pick_Fuel type').set_value('Electric').run()
    app.selectbox(key='pick_Fuel type').set_value('Hybrid').run()
    assert app.session_state['pick_Engine'] != 'Electric'
    assert not app.exception


def test_every_vibe_runs(app):
    from vibes import VIBES
    for vibe in VIBES:
        app.button_group(key='vibe').set_value(vibe.key).run()
        assert not app.exception, vibe.key
        assert listing_ids(app), vibe.key


@pytest.mark.parametrize('feature,value,label', [
    ('Fuel type', 'Diesel', 'Fuel'), ('Transmission', 'Manual', 'Gearbox'),
    ('Drivetrain', 'RWD', 'Drivetrain'),
])
def test_changing_a_dropdown_makes_results_follow_it(app, feature, value, label):
    # Regression: at the default weight, picking Diesel returned 1 diesel out of 5.
    untouched = app.session_state['w_Price(USD)']
    app.selectbox(key=f'pick_{feature}').set_value(value).run()
    assert app.session_state[f'w_{feature}'] == 0.5
    assert app.session_state['w_Price(USD)'] == untouched
    assert spec(app, label) == [value] * 5


def test_boost_works_inside_a_vibe_and_a_new_vibe_resets_it(app):
    from vibes import VIBES_BY_KEY
    app.button_group(key='vibe').set_value('trail').run()  # fires the preset loader
    assert app.session_state['w_Fuel type'] == 0.0  # Trail Rig ignores fuel by default
    app.selectbox(key='pick_Fuel type').set_value('Diesel').run()
    assert app.session_state['w_Fuel type'] == 0.5
    assert spec(app, 'Fuel') == ['Diesel'] * 5
    app.button_group(key='vibe').set_value('daily').run()
    assert app.session_state['w_Fuel type'] == VIBES_BY_KEY['daily'].weights['Fuel type']


def test_cards_announce_rank_and_point_to_the_right_spreadsheet_line(app):
    first_card = next(m.value for m in app.markdown if 'class="car-head"' in m.value)
    assert '<span class="sr-only">Recommendation </span>1</span>' in first_card
    # Listing 1561 (the Tiguan) is line 1,563 of final_data.csv: header + 1-based rows.
    assert any(c.value.startswith('Listing ID 1561 (line 1,563 of final_data.csv') for c in app.caption)


def test_rare_vibe_says_the_list_is_complete_and_offers_supercars(app):
    app.button_group(key='vibe').set_value('hyper').run()
    assert app.info[0].value.startswith('Only 4 listings in this inventory match Hypercar')
    app.button(key='related_vibe').click().run()
    assert app.session_state['vibe'] == 'super' and len(listing_ids(app)) == 5
    assert not app.info  # a full Supercar list needs no notice


def test_rare_vibe_notice_hides_when_the_price_limit_is_the_cause(app):
    app.button_group(key='vibe').set_value('hyper').run()
    app.number_input(key='max_price').set_value(1_000_000).run()  # keeps only the 2 Revueltos
    assert len(listing_ids(app)) == 2 and not app.info


def test_driven_new_cars_carry_a_check_and_the_default_search_does_not(app):
    assert not any('car-row check' in m.value for m in app.markdown)  # default asks for Used
    app.selectbox(key='pick_State').set_value('new').run()
    app.slider(key='pick_Mileage').set_value(8_000).run()
    app.slider(key='pick_Year').set_value(2024).run()
    app.slider(key='w_Mileage').set_value(1.0).run()
    ids = listing_ids(app)
    assert ids[0] == 8686  # 2024 Ford Edge SEL, listed new with 7,867 mi
    cards = [m.value for m in app.markdown if 'class="car-head"' in m.value]
    assert all('<span class="tag">Check</span>Listed as new with' in c for c in cards)
    assert 'Listed as new with 7,867 mi' in cards[0] and 'New, as listed' in cards[0]
    assert spec(app, 'Condition')[0] == 'New (as listed; 7,867 miles is unusual for a new car)'


def test_small_dataset_outside_the_preset_ranges_still_opens_every_vibe(monkeypatch, tmp_path):
    """Presets assume the full inventory (year 2020, $1M hypercar, Hybrid, 4WD...). A dataset
    with only 2022-2024 front-drive gasoline cars under $60k used to crash on first load."""
    from vibes import VIBES
    rows = pd.read_csv(ROOT / 'final_data.csv')
    rows = rows[(rows['Year'] >= 2022) & (rows['Price(USD)'] < 60_000) & (rows['Fuel type'] == 'Gasoline')
                & (rows['Drivetrain'] == 'FWD')].head(6)
    path = tmp_path / 'narrow.csv'
    rows.to_csv(path, index=False)
    at = start(monkeypatch, data=path, photos=tmp_path / 'none.csv')
    assert not at.exception
    assert at.session_state['pick_Year'] == 2022 and len(listing_ids(at)) == 5
    for vibe in VIBES:
        at.button_group(key='vibe').set_value(vibe.key).run()
        assert not at.exception, vibe.key
        assert at.session_state['pick_Fuel type'] == 'Gasoline', vibe.key


def test_dropdowns_never_offer_unknown(app):
    for col in ['State', 'Drivetrain', 'Fuel type', 'Transmission', 'Engine']:
        options = app.selectbox(key=f'pick_{col}').options
        assert options and 'Unknown' not in options, col
    assert 'Other' in app.selectbox(key='pick_Fuel type').options  # a stated fuel stays


def test_default_pick_skips_unknown_even_when_it_is_most_common(monkeypatch, tmp_path):
    rows = pd.read_csv(ROOT / 'final_data.csv').iloc[:12].copy()
    rows['Drivetrain'] = ['Unknown'] * 8 + ['FWD'] * 3 + ['AWD']  # Unknown is the mode
    rows['Transmission'] = 'Unknown'  # nothing stated at all: Unknown is the only choice left
    path = tmp_path / 'mostly_unknown.csv'
    rows.to_csv(path, index=False)
    at = start(monkeypatch, data=path, photos=tmp_path / 'none.csv')
    assert not at.exception
    assert at.selectbox(key='pick_Drivetrain').value == 'FWD'
    assert at.selectbox(key='pick_Drivetrain').options == ['AWD', 'FWD']
    assert at.selectbox(key='pick_Transmission').options == ['Unknown']
