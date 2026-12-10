"""Year-matched car photos from Wikimedia Commons.

The listings have no photos. A model's Wikipedia lead image is almost always the
newest generation (a 2020 BMW M2 would show the 2023+ body), so instead we look for a
Commons photo whose FILE NAME STARTS WITH the listing's year, make and nameplate,
e.g. "2020 BMW M2 Competition 1.jpg". If none exists for the exact year we try one
year either side (usually the same generation) and say which year is shown. If
nothing matches, we show no photo rather than a wrong generation.

Steps for one listing:
1. Nameplate: model names mix nameplate and trim ("Cherokee Latitude Lux",
   "Grand Cherokee L Laredo"). We ask Wikipedia which of "Make W1 W2" / "Make W1"
   is a real article (one request) and take the longest. That stops "Grand
   Cherokee" from accepting a "Grand Wagoneer" photo.
2. Commons search: one request per year tried, for files titled
   "<year> <make> <nameplate>...".
3. Filter: the name must start with exactly that text (a year elsewhere in the
   name is often an event date: "RM Sotheby's 2016 - Shelby GT350 - 1966.jpg"),
   must be a photo format, and must not be a rear/interior/detail shot.
4. Rank: more trim words matched first, then front views, then search order.
"""

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

WIKIPEDIA_API = 'https://en.wikipedia.org/w/api.php'
COMMONS_API = 'https://commons.wikimedia.org/w/api.php'
USER_AGENT = 'car-recommender-app/1.0 (student project; Streamlit)'

# Makes whose spelling in the data differs from Wikipedia/Commons titles.
MAKE_ALIASES = {
    'Am General': 'AM General',
    'FIAT': 'Fiat',
    'INEOS': 'Ineos',
    'INFINITI': 'Infiniti',
    'MINI': 'Mini',
    'RAM': 'Ram',
    'smart': 'Smart',
}

PHOTO_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.webp')

# Sub-brands that are not a nameplate on their own ("AMG EQE" is not "AMG GT", and Audi
# "RS 5" is not "RS Q8" or "RS e-tron GT").
NOT_A_NAMEPLATE_ALONE = {'AMG', 'Maybach', 'RS'}

# Words that, right after a nameplate, make it a DIFFERENT car: Mustang vs Mustang
# Mach-E, Rogue vs Rogue Sport, Range Rover vs Range Rover Evoque, Prius vs Prius c,
# Bronco vs Bronco Sport, Corolla vs Corolla Cross. A photo continuing with one of
# these is rejected unless the listing's own trim starts with the same word. This
# also rejects some same-car photos (a "Wrangler Sport" photo for a "Wrangler
# Rubicon"), which is the safe direction.
SUBMODEL_WORDS = {'sport', 'mach-e', 'cross', 'evoque', 'velar', 'connect', 'c', 'v', 'l', 'ev', 'euv',
                  'prime', 'prado', 'alltrack', 'sportwagen', 'trac', 'hybrid', 'max', 'classic',
                  # A different vehicle (Encore GX, RS e-tron GT, Elantra N, Tiguan Allspace)...
                  'gx', 'e-tron', 'n', 'allspace',
                  }
# Words that mean a different-looking car wherever they appear in the title, so the whole
# title is checked, not just the next word ("Challenger SRT Demon 170", "Arteon R-Line
# Shooting Break"): widebody halo versions and different body styles.
HALO_WORDS = {'trx', 'raptor', 'demon', 'avant', 'shooting'}
# Shots that don't show what the car looks like.
NOT_A_CAR_SHOT = re.compile(
    # Letter boundaries, not \b: titles glue dates onto words ("rear6.21.20").
    r'(?<![A-Za-z])(rear|rearview|back|interior|inside|dashboard|dash|cockpit|engine|motor|badge|emblem|logo|wheel|rim|'
    r'seat|seats|trunk|boot|detail|taillight|tail light|headlight|steering|gauge|gauges|key)(?![A-Za-z])',
    re.IGNORECASE)


@dataclass(frozen=True)
class Photo:
    image_url: str
    title: str      # file name without "File:" and extension, e.g. "2020 BMW M2 Competition 1"
    page_url: str   # Commons file page (author and license are shown there)
    year: int       # model year in the file name
    exact: bool     # True if `year` is the listing's own model year


class ApiError(RuntimeError):
    """An error reported inside a MediaWiki API response (e.g. "Search is currently too busy")."""

    def __init__(self, code: str, info: str):
        super().__init__(f"MediaWiki API error {code}: {info}")
        self.code, self.info = code, info


def api_get(url: str, params: dict, timeout: float = 8.0) -> dict:
    """GET a MediaWiki API. HTTP errors (including 429 rate limits) and API errors are raised."""
    query = urllib.parse.urlencode({**params, 'format': 'json', 'formatversion': 2})
    request = urllib.request.Request(f'{url}?{query}', headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.load(response)
    if 'error' in data:
        raise ApiError(str(data['error'].get('code', '')), str(data['error'].get('info', data['error'])))
    return data


def _normalize(text: str) -> str:
    return ' '.join(text.replace('_', ' ').split()).casefold()


TITLES_PER_REQUEST = 50  # MediaWiki's limit for the `titles` parameter


def _nameplate_candidates(make: str, model: str):
    words = model.split()
    make = MAKE_ALIASES.get(make, make)
    return [(n, f"{make} {' '.join(words[:n])}") for n in (2, 1) if len(words) >= n]


def nameplate_lengths(pairs, get=api_get) -> dict:
    """{(make, model): nameplate length} for many listings, checking 50 titles per request.

    The nameplate is the longest of "Make W1 W2" / "Make W1" that is an existing,
    non-disambiguation Wikipedia article (redirects count: "Ford F-250" -> "Ford
    F-Series"). If neither exists we assume two words when there are two, the
    stricter choice. An empty model gets 0.
    """
    pairs = list(dict.fromkeys(pairs))
    titles = list(dict.fromkeys(t for make, model in pairs for _, t in _nameplate_candidates(make, model)))
    normalized, redirects, real = {}, {}, set()
    for start in range(0, len(titles), TITLES_PER_REQUEST):
        batch = titles[start:start + TITLES_PER_REQUEST]
        query = get(WIKIPEDIA_API, {'action': 'query', 'titles': '|'.join(batch), 'redirects': 1,
                                    'prop': 'pageprops', 'ppprop': 'disambiguation'}).get('query', {})
        normalized.update({x['from']: x['to'] for x in query.get('normalized', [])})
        redirects.update({x['from']: x['to'] for x in query.get('redirects', [])})
        real.update(p['title'] for p in query.get('pages', [])
                    if not p.get('missing') and not p.get('invalid')
                    and 'disambiguation' not in p.get('pageprops', {}))
    result = {}
    for make, model in pairs:
        words = model.split()
        result[(make, model)] = min(2, len(words))
        for n, title in _nameplate_candidates(make, model):
            title = normalized.get(title, title)
            if redirects.get(title, title) in real:
                result[(make, model)] = n
                break
        if words and words[0] in NOT_A_NAMEPLATE_ALONE:
            result[(make, model)] = max(result[(make, model)], min(2, len(words)))
    return result


def nameplate_length(make: str, model: str, get=api_get) -> int:
    """Nameplate length for a single listing (see nameplate_lengths)."""
    return nameplate_lengths([(make, model)], get=get)[(make, model)]


def _score(file_title: str, prefix: str, trim_words: list):
    """Rank key for a Commons file title, or None if it isn't a usable photo of this car."""
    name = file_title[5:] if file_title.startswith('File:') else file_title
    stem, dot, ext = name.rpartition('.')
    if not dot or f'.{ext.lower()}' not in PHOTO_EXTENSIONS:
        return None
    text = _normalize(stem)
    if not text.startswith(prefix):
        return None
    rest = text[len(prefix):]
    if rest and rest[0].isalnum():  # "2021 jeep cherokee" must not match "2021 jeep cherokees..."
        return None
    if NOT_A_CAR_SHOT.search(rest):
        return None
    next_word = re.match(r'[\w-]*', rest.lstrip(' -,()')).group(0)
    n_line = next_word == 'n' and re.match(r'[\s-]*n[\s-]+line(?![\w])', rest)  # appearance package, same body
    if next_word in SUBMODEL_WORDS and not n_line and not (trim_words and trim_words[0].casefold() == next_word):
        return None  # a different car that shares the nameplate (e.g. Mustang Mach-E)
    listed = {w.casefold() for w in trim_words}
    if any(w in HALO_WORDS and w not in listed for w in re.findall(r'[\w-]+', rest)):
        return None  # a halo version (Ram TRX) or other body (Avant wagon) the listing isn't
    matched = 0  # how many of the listing's trim words follow the nameplate, in order
    remaining = rest
    for word in trim_words:
        remaining = remaining.lstrip(' -,()')
        w = word.casefold()
        if remaining.startswith(w) and (len(remaining) == len(w) or not remaining[len(w)].isalnum()):
            remaining = remaining[len(w):]
            matched += 1
        else:
            break
    front = 1 if re.search(r'\bfront\b', text) else 0
    return (matched, front)


def search_commons(year: int, make: str, nameplate: str, trim_words: list, get=api_get):
    """Best photo titled "<year> <make> <nameplate>...", or None."""
    prefix = _normalize(f'{year} {make} {nameplate}')
    data = get(COMMONS_API, {
        'action': 'query', 'generator': 'search', 'gsrnamespace': 6, 'gsrlimit': 30,
        'gsrsearch': f'intitle:"{year} {make} {nameplate}"',
        'prop': 'imageinfo', 'iiprop': 'url', 'iiurlwidth': 640,
    })
    best = None
    for page in data.get('query', {}).get('pages', []):
        score = _score(page.get('title', ''), prefix, trim_words)
        info = (page.get('imageinfo') or [{}])[0]
        url = info.get('thumburl') or info.get('url')
        if score is None or not url:
            continue
        key = (score[0], score[1], -page.get('index', 0))
        if best is None or key > best[0]:
            title = page['title'][5:].rpartition('.')[0]
            best = (key, url, title, info.get('descriptionurl', ''))
    return None if best is None else best[1:]


def find_photo(make: str, model: str, year: int, get=api_get, nameplate_n=None):
    """Year-matched Photo for a listing, or None if Commons has no suitable photo.

    Tries the exact model year first, then year - 1 and year + 1. `nameplate_n` can be
    passed in when already known (the offline build computes them in batches).
    """
    words = model.split()
    n = nameplate_length(make, model, get=get) if nameplate_n is None else nameplate_n
    if n == 0:
        return None
    commons_make = MAKE_ALIASES.get(make, make)
    nameplate, trim_words = ' '.join(words[:n]), words[n:]
    for candidate_year in (year, year - 1, year + 1):
        found = search_commons(candidate_year, commons_make, nameplate, trim_words, get=get)
        if found:
            url, title, page_url = found
            return Photo(url, title, page_url, candidate_year, candidate_year == year)
    return None
