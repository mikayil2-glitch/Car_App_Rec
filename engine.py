"""Parse the listings' free-text engine descriptions into a cylinder category and a size.

Why this exists: the original cleaning (CleanDatasetForML.ipynb, `normalize_engine`)
mislabelled thousands of engines. It matched "2.5" as a 5-cylinder (so every 2.5 L
four-cylinder Mazda/Subaru/Toyota became "5-Cylinder"), missed the hyphenated forms
"I-4" and "V-6" that most listings use (those fell through to bare sizes like "2L"),
and called any "1.5" a 4-cylinder, including 1.5 L three-cylinders. The result mixed
sizes ("2L"), layouts ("V6") and counts ("4-Cylinder") in one column.

Here the category is always the cylinder count read from the text ("I-4", "V6", "H-4",
"W12", "Inline 4", "6 Cyl"), or Electric, Rotary, or Unknown when the text doesn't
say (e.g. just "Gas" or "2.0L Turbocharged"). We never guess cylinders from size.
"""

import re

UNKNOWN = 'Unknown'
ELECTRIC = 'Electric'
ROTARY = 'Rotary'
VALID_CYLINDERS = {2, 3, 4, 5, 6, 8, 10, 12, 16}

# A layout letter (I, V, H = flat/boxer, W, L = inline, F = flat, IC = inline) right before
# the count, optionally hyphenated: I-4, V6, H-4, W12, IC4, and lowercase "v8" (one listing
# writes it that way; other lowercase letters stay out so words can't match). Not preceded by a letter or
# digit, so "16V" (valves) and "V-Tec" never match.
_LAYOUT = re.compile(r'(?<![A-Za-z0-9])(?:IC|I|V|v|H|W|L|F)-?(\d{1,2})(?![0-9])')
_WORDS = re.compile(r'(?i)(?<![a-z])(?:inline|flat|straight)[- ]?(\d{1,2})(?![0-9])')
_CYL = re.compile(r'(?i)(?<![0-9.])(\d{1,2})[- ]?cyl')
_LITRES = re.compile(r'(?i)(?<![0-9.])(\d{1,2}(?:\.\d)?)\s?L(?![a-z])')
_ELECTRIC = re.compile(r'(?i)^\s*electric\s*$')
_ROTARY = re.compile(r'(?i)rotary|renesis')


def cylinders(text: str):
    """Cylinder count stated in the text, or None."""
    for pattern in (_LAYOUT, _WORDS, _CYL):
        for match in pattern.finditer(text):
            count = int(match.group(1))
            if count in VALID_CYLINDERS:
                return count
    return None


def litres(text: str):
    """Displacement in litres stated in the text ("2.5L", "3.8 L", "2L"), or None."""
    match = _LITRES.search(text)
    if not match:
        return None
    size = float(match.group(1))
    return size if 0.6 <= size <= 8.5 else None


def parse_engine(text, fuel=None) -> tuple:
    """(category, litres) for one raw engine description.

    Some hybrids and gas cars list their engine as just "electric" (CR-V Hybrid, Prius,
    NSX). With `fuel` given, Electric is kept only for EVs; the others become Unknown,
    because the text doesn't say what their gas engine is.
    """
    text = '' if text is None else str(text)
    if _ELECTRIC.match(text):
        return (ELECTRIC if fuel in (None, 'Electric') else UNKNOWN), None
    size = litres(text)
    if _ROTARY.search(text):
        return ROTARY, size
    count = cylinders(text)
    return (f'{count}-Cylinder' if count else UNKNOWN), size
