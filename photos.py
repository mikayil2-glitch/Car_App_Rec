"""Representative model photos from Wikipedia.

The listings have no photos, so we show the main image of the model's Wikipedia
article (e.g. "Jeep Cherokee" for a "Jeep Cherokee Latitude Lux"). It shows the
model, not the specific car for sale, and may be a different generation.

Lookups use Wikipedia's page-summary API, which follows redirects and returns the
article's lead image. No API key is needed.
"""

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

SUMMARY_URL = 'https://en.wikipedia.org/api/rest_v1/page/summary/{}'
USER_AGENT = 'car-recommender-app/1.0 (student project; Streamlit)'

# Makes whose spelling in the data differs from Wikipedia article titles.
MAKE_ALIASES = {
    'Am General': 'AM General',
    'FIAT': 'Fiat',
    'INEOS': 'Ineos',
    'INFINITI': 'Infiniti',
    'MINI': 'Mini',
    'RAM': 'Ram',
    'smart': 'Smart',
}


@dataclass(frozen=True)
class Photo:
    image_url: str
    page_title: str
    page_url: str


def candidate_titles(make: str, model: str) -> list:
    """Article titles to try, most specific first: make + first two model words, then one."""
    make = MAKE_ALIASES.get(make, make)
    words = model.split()
    titles = []
    for n in (2, 1):
        if len(words) >= n:
            title = f"{make} {' '.join(words[:n])}"
            if title not in titles:
                titles.append(title)
    return titles


def fetch_summary(title: str, timeout: float = 5.0):
    """Return the page summary as a dict, or None if no such article exists.

    Network and server errors are raised, not hidden, so callers can tell
    "no photo exists" apart from "the lookup failed".
    """
    url = SUMMARY_URL.format(urllib.parse.quote(title.replace(' ', '_'), safe=''))
    request = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return None
        raise


def find_photo(make: str, model: str, fetch=fetch_summary):
    """Return a Photo for the first matching article with a lead image, or None."""
    for title in candidate_titles(make, model):
        summary = fetch(title)
        if not summary or summary.get('type') != 'standard':
            continue  # missing article or disambiguation page
        image = (summary.get('thumbnail') or {}).get('source')
        if image:
            return Photo(
                image_url=image,
                page_title=summary.get('title', title),
                page_url=summary.get('content_urls', {}).get('desktop', {}).get('page', ''),
            )
    return None
