"""End-to-end checks that run app.py headlessly with Streamlit's AppTest."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parent.parent / 'app.py')


@pytest.fixture
def app(monkeypatch):
    monkeypatch.chdir(Path(APP).parent)  # the app reads its CSVs from the working directory
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    return at


def result_lines(at, prefix):
    """The `prefix` line ("Fuel: ...", "Gearbox: ...") of each result card."""
    return [m.value for e in at.expander for m in e.markdown if m.value.startswith(prefix)]


def test_picking_electric_returns_electric_cars(app):
    # Regression: Engine stayed on 4-Cylinder, so all five results were gas cars.
    app.selectbox(key='pick_Fuel type').set_value('Electric').run()
    assert app.session_state['pick_Engine'] == 'Electric'
    fuels = result_lines(app, 'Fuel: ')
    assert fuels == ['Fuel: Electric'] * 5


def test_leaving_electric_resets_the_engine(app):
    app.selectbox(key='pick_Fuel type').set_value('Electric').run()
    app.selectbox(key='pick_Fuel type').set_value('Hybrid').run()
    assert app.session_state['pick_Engine'] != 'Electric'
    assert not app.exception


def test_every_vibe_runs(app):
    from vibes import VIBES
    for vibe in VIBES:
        app.session_state['vibe'] = vibe.key
        app.run()
        assert not app.exception, vibe.key
        assert result_lines(app, 'Model year: '), vibe.key


@pytest.mark.parametrize('feature,value,prefix', [
    ('Fuel type', 'Diesel', 'Fuel: '), ('Transmission', 'Manual', 'Gearbox: '),
    ('Drivetrain', 'RWD', 'Drivetrain: '),
])
def test_changing_a_dropdown_makes_results_follow_it(app, feature, value, prefix):
    # Regression: at the default weight, picking Diesel returned 1 diesel out of 5.
    untouched = app.session_state['w_Price(USD)']
    app.selectbox(key=f'pick_{feature}').set_value(value).run()
    assert app.session_state[f'w_{feature}'] == 0.5
    assert app.session_state['w_Price(USD)'] == untouched
    assert result_lines(app, prefix) == [f'{prefix}{value}'] * 5


def test_boost_works_inside_a_vibe_and_a_new_vibe_resets_it(app):
    from vibes import VIBES_BY_KEY
    app.button_group(key='vibe').set_value('trail').run()  # fires the preset loader
    assert app.session_state['w_Fuel type'] == 0.0  # Trail Rig ignores fuel by default
    app.selectbox(key='pick_Fuel type').set_value('Diesel').run()
    assert app.session_state['w_Fuel type'] == 0.5
    assert result_lines(app, 'Fuel: ') == ['Fuel: Diesel'] * 5
    app.button_group(key='vibe').set_value('daily').run()
    assert app.session_state['w_Fuel type'] == VIBES_BY_KEY['daily'].weights['Fuel type']
