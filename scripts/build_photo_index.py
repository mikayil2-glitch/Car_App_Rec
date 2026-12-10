"""Build photo_index.csv: one year-matched Wikimedia Commons photo per (Year, Make, Model).

Run once, offline, whenever final_data.csv changes:

    python scripts/build_photo_index.py            # all listings (~1.5-2 hours)
    python scripts/build_photo_index.py --limit 50 # quick trial on 50 random cars

Why offline: Wikimedia rate-limits after ~12 rapid requests, and one page of
results needs up to 20, so live lookups in the app fail. The app reads this file
instead and makes no network requests for photos.

Every API response is cached in .photo_cache/, so an interrupted run resumes where
it stopped and identical searches (all trims of one nameplate and year) are only
requested once. Requests are sequential with a delay, and 429 / 5xx / timeouts
back off and retry.
"""
import argparse
import csv
import hashlib
import http.client
import json
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

import photos  # noqa: E402

CACHE_DIR = ROOT / '.photo_cache'
OUTPUT = ROOT / 'photo_index.csv'
FIELDS = ['Year', 'Make', 'Model', 'image_url', 'title', 'page_url', 'photo_year', 'exact']


def cached_polite_get(delay: float):
    CACHE_DIR.mkdir(exist_ok=True)
    stats = {'requests': 0, 'cached': 0, 'waits': 0}

    def get(url, params):
        key = hashlib.sha256(json.dumps([url, sorted(params.items())], default=str).encode()).hexdigest()
        path = CACHE_DIR / f'{key}.json'
        if path.exists():
            stats['cached'] += 1
            return json.loads(path.read_text())
        for attempt in range(8):
            try:
                data = photos.api_get(url, params)
                break
            except urllib.error.HTTPError as err:
                if err.code != 429 and err.code < 500:
                    raise
                wait = int(err.headers.get('Retry-After') or 0) or min(30 * (attempt + 1), 300)
                reason = f'HTTP {err.code}'
            # Dropped connections (RemoteDisconnected, ConnectionResetError) are not URLErrors.
            except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as err:
                wait, reason = 20 * (attempt + 1), f'network: {err}'
            except photos.ApiError as err:  # e.g. "Search is currently too busy"
                wait, reason = min(30 * (attempt + 1), 300), f'API: {err.info}'
            stats['waits'] += 1
            print(f'    {reason}; waiting {wait}s', flush=True)
            time.sleep(wait)
        else:
            raise RuntimeError(f'Gave up after 8 attempts: {url} {params}')
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data))
        tmp.replace(path)  # atomic: a crash never leaves a half-written cache file
        stats['requests'] += 1
        time.sleep(delay)
        return data

    return get, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--limit', type=int, help='only N random (Year, Make, Model) combos, for a trial')
    parser.add_argument('--delay', type=float, default=1.5, help='seconds between live requests')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()

    data = pd.read_csv(ROOT / 'final_data.csv')
    counts = data.groupby(['Year', 'Make', 'Model']).size()
    combos = counts.index.tolist()
    if args.limit:
        combos = pd.Series(combos).sample(min(args.limit, len(combos)), random_state=0).tolist()
    get, stats = cached_polite_get(args.delay)

    pairs = sorted({(make, model) for _, make, model in combos})
    print(f'{len(combos)} (year, make, model) combos; checking {len(pairs)} nameplates...', flush=True)
    nameplates = photos.nameplate_lengths(pairs, get=get)

    rows = []
    started = time.time()
    for i, (year, make, model) in enumerate(combos, 1):
        photo = photos.find_photo(make, str(model), int(year), get=get, nameplate_n=nameplates[(make, model)])
        rows.append({'Year': year, 'Make': make, 'Model': model,
                     'image_url': photo.image_url if photo else '', 'title': photo.title if photo else '',
                     'page_url': photo.page_url if photo else '', 'photo_year': photo.year if photo else '',
                     'exact': photo.exact if photo else ''})
        if i % 100 == 0 or i == len(combos):
            found = sum(1 for r in rows if r['image_url'])
            print(f'  {i}/{len(combos)}  photos so far {found / i:.0%}  live requests {stats["requests"]}  '
                  f'cache hits {stats["cached"]}  backoffs {stats["waits"]}  {time.time() - started:.0f}s',
                  flush=True)

    with open(args.output, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Coverage, by combo and weighted by how many listings each combo has.
    df = pd.DataFrame(rows)
    df['listings'] = [counts[(r['Year'], r['Make'], r['Model'])] for r in rows]
    exact = df['exact'].astype(str) == 'True'
    near = df['image_url'].ne('') & ~exact
    for name, weight in [('combos', None), ('listings', df['listings'])]:
        w = weight if weight is not None else pd.Series(1, index=df.index)
        total = w.sum()
        print(f'{name}: exact year {w[exact].sum() / total:.1%} | adjacent year {w[near].sum() / total:.1%} '
              f'| no photo {w[~exact & ~near].sum() / total:.1%}')
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
