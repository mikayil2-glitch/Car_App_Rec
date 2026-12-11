"""Map the listings' free-text gearbox and fuel descriptions to the app's categories.

Why this exists: the original cleaning (CleanDatasetForML.ipynb) was inconsistent.
- Gearbox: "Automatic CVT" (711 listings) became Automatic while "CVT" became CVT, so
  the CVT choice missed most CVTs. "6-Speed M/T", "5-Speed M/T" and "MT" became Other
  instead of Manual, and "Auto, CVT Manual Mode" became Manual. Dual-clutch gearboxes
  (PDK, DCT) became Other although they shift themselves like any automatic.
- Fuel: "Premium Unleaded" became its own "Premium" category instead of Gasoline,
  while "Regular Unleaded" became Gasoline.

Gearbox categories: CVT, Manual (a clutch pedal), Automatic (shifts itself, including
dual-clutch and single-speed EV gearboxes), or Unknown when the text doesn't say
("8-Speed", "Not Specified", "–"). Each ambiguous text was checked against the cars
that carry it: "7-Speed Manual Dual Clutch" is McLaren's 650S dual-clutch, "Automated
Manual" the Aventador's single-clutch automatic, "Variable" Nissan's CVT, "8-Speed A"
Mazda's CX-70/CX-90 automatic.
"""

import re

UNKNOWN = 'Unknown'

_CVT = re.compile(r'(?i)cvt|continuously variable|^\s*variable\s*$|xtronic|(?<![a-z])ivt(?![a-z])')
# "Automatic with Manual Mode", "Automated Manual" and "Clutchless Manual" have no clutch
# pedal, so anything that also says automatic/automated/clutchless is not a manual.
_AUTO = re.compile(r'(?i)auto|a/t|(?<![a-z])at(?![a-z])|clutchless|tiptronic|steptronic|shiftronic|'
                   r'geartronic|s ?tronic|pdk|doppelkupplung|dual[- ]clutch|double[- ]clutch|'
                   r'(?<![a-z])dct(?![a-z])|single[- ]speed|1-speed|fixed gear|dual shift mode|'
                   r'(?:^|[\s\d])a\s*$|^\s*select\s*$')
_MANUAL = re.compile(r'(?i)manual|m/t|(?<![a-z])mt(?![a-z])')


def parse_transmission(text) -> str:
    text = '' if text is None else str(text)
    if _CVT.search(text):
        return 'CVT'
    if _AUTO.search(text):
        return 'Automatic'
    if _MANUAL.search(text):
        return 'Manual'
    return UNKNOWN


# Placeholders listings use when they don't state the fuel (108 "–" and 4 "Unspecified"
# in pre_cleaned_data.csv). They mean "not listed", not a fuel, so they become Unknown
# like the other columns' missing values; "Other" stays for stated but uncommon fuels.
FUEL_NOT_LISTED = {'', '–', '-', 'unspecified', 'nan'}


def parse_fuel(text) -> str:
    """Same rules as the notebook's normalize_fuel_type, except premium gas is Gasoline
    and a missing fuel is Unknown."""
    fuel = '' if text is None else str(text).strip().lower()
    if fuel in FUEL_NOT_LISTED:
        return 'Unknown'
    if 'gasoline' in fuel or 'unleaded' in fuel:
        return 'Gasoline'
    if 'diesel' in fuel:
        return 'Diesel'
    if 'hybrid' in fuel:
        return 'Hybrid'
    if 'electric' in fuel or 'phev' in fuel or 'plug-in' in fuel:
        return 'Electric'
    if 'natural gas' in fuel:
        return 'CNG'
    if 'flex fuel' in fuel or 'e85' in fuel:
        return 'Flex Fuel'
    return 'Other'
