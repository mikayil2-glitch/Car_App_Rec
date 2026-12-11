"""Engine parsing on real strings from pre_cleaned_data.csv. Expected values come from
reading the text (and knowing the car), not from the parser."""
import pytest

from engine import parse_engine

CASES = [
    # The original cleaning called all of these "5-Cylinder" because they contain "2.5".
    ('SKYACTIV-G 2.5L I-4 gasoline direct injection, DOHC, variable va', ('4-Cylinder', 2.5)),
    ('2.5L H-4 gasoline direct injection, DOHC, variable valve control', ('4-Cylinder', 2.5)),  # Subaru boxer
    ('2.5L H4 16V GDI DOHC', ('4-Cylinder', 2.5)),
    ('2.5L V-6 gasoline direct injection, DOHC, VVT-i variable valve c', ('6-Cylinder', 2.5)),
    # Hyphenated forms the original missed (they became bare sizes "2L", "3L").
    ('2L I-4 gasoline direct injection, DOHC, variable valve control,', ('4-Cylinder', 2.0)),
    ('3L V-6 gasoline direct injection, DOHC, variable valve control,', ('6-Cylinder', 3.0)),
    ('3L I-6 gasoline direct injection, DOHC, variable valve control,', ('6-Cylinder', 3.0)),
    # 1.5 L three-cylinders the original called 4-Cylinder.
    ('EcoBoost 1.5L I-3 port/direct injection, DOHC, Ti-VCT variable v', ('3-Cylinder', 1.5)),
    ('1.5L I3 12V PDI DOHC Turbo', ('3-Cylinder', 1.5)),
    # "16V" is valves, not a V16; the count is the I4.
    ('2.0L I4 16V GDI DOHC Turbo Hybrid', ('4-Cylinder', 2.0)),
    ('Pentastar 3.6L V-6 DOHC, variable valve control, regular unleade', ('6-Cylinder', 3.6)),
    ('5.7L V8 16V MPFI OHV', ('8-Cylinder', 5.7)),
    ('v8', ('8-Cylinder', None)),
    ('2.0L 16v DOHC', ('Unknown', 2.0)),
    ('6.0L W12 48V GDI DOHC Twin Turbo', ('12-Cylinder', 6.0)),
    ('8.0L W16 64V GDI DOHC Turbo', ('16-Cylinder', 8.0)),
    ('3.3 IC6 G', ('6-Cylinder', None)),
    ('Inline 4 2.0 Li', ('4-Cylinder', None)),
    ('RENESIS 1.3L Rotary premium unleaded, engine with 197HP', ('Rotary', 1.3)),
    ('electric', ('Electric', None)),
    # Not enough information: never guess cylinders from size.
    ('Gas', ('Unknown', None)),
    ('Turbo Gas', ('Unknown', None)),
    ('2.0L Turbocharged', ('Unknown', 2.0)),
    ('3.8 L', ('Unknown', 3.8)),
    ('–', ('Unknown', None)),
    ('0.0', ('Unknown', None)),
    ('302-4V', ('Unknown', None)),
    (None, ('Unknown', None)),
]


@pytest.mark.parametrize('text,expected', CASES)
def test_parse_engine(text, expected):
    assert parse_engine(text) == expected


def test_electric_text_on_a_non_ev_is_unknown():
    # Real listings: a 2025 CR-V Hybrid and a gasoline Jeep Wagoneer whose engine text is "electric".
    assert parse_engine('electric', 'Hybrid') == ('Unknown', None)
    assert parse_engine('electric', 'Gasoline') == ('Unknown', None)
    assert parse_engine('electric', 'Electric') == ('Electric', None)
