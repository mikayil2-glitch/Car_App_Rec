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
