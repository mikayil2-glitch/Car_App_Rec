"""Tests for year-matched photos. No network: the MediaWiki API is replaced by a fake.

File names in these tests are modeled on real Wikimedia Commons titles seen while
building this (e.g. "2020 BMW M2 Competition 1.jpg", and the auction photo
"Paris - RM Sotheby's 2016 - Shelby GT350 - 1966 - 001.jpg").
"""
import urllib.error

import pytest

from photos import COMMONS_API, NOT_A_CAR_SHOT, WIKIPEDIA_API, find_photo, nameplate_length


class FakeWiki:
    """Fake MediaWiki API: `articles` are existing Wikipedia titles (value = redirect
    target or None), `files` maps a Commons search phrase to file titles."""

    def __init__(self, articles=(), files=None, disambiguation=()):
        self.articles = dict(articles) if isinstance(articles, dict) else {a: None for a in articles}
        self.files = files or {}
        self.disambiguation = set(disambiguation)
        self.calls = []

    def __call__(self, url, params):
        self.calls.append((url, params.get('titles') or params.get('gsrsearch')))
        if url == WIKIPEDIA_API:
            redirects, pages = [], []
            for title in params['titles'].split('|'):
                if title not in self.articles:
                    pages.append({'title': title, 'missing': True})
                    continue
                target = self.articles[title] or title
                if target != title:
                    redirects.append({'from': title, 'to': target})
                props = {'disambiguation': ''} if target in self.disambiguation else {}
                pages.append({'title': target, 'pageprops': props})
            return {'query': {'redirects': redirects, 'pages': pages}}
        assert url == COMMONS_API
        phrase = params['gsrsearch'].removeprefix('intitle:"').removesuffix('"')
        titles = self.files.get(phrase, [])
        return {'query': {'pages': [
            {'title': f'File:{t}', 'index': i + 1,
             'imageinfo': [{'thumburl': f'https://img/{i}', 'descriptionurl': f'https://commons/{t}'}]}
            for i, t in enumerate(titles)]}} if titles else {'batchcomplete': True}


# ------------------------------------------------------------- nameplate

def test_nameplate_prefers_two_word_article():
    wiki = FakeWiki(articles=['Jeep Grand Cherokee', 'Jeep Grand'])
    assert nameplate_length('Jeep', 'Grand Cherokee L Laredo', get=wiki) == 2


def test_nameplate_falls_back_to_one_word():
    wiki = FakeWiki(articles=['Jeep Cherokee'])
    assert nameplate_length('Jeep', 'Cherokee Latitude Lux', get=wiki) == 1


def test_nameplate_follows_redirects():
    wiki = FakeWiki(articles={'Ford F-250': 'Ford F-Series', 'Ford F-Series': None})
    assert nameplate_length('Ford', 'F-250 XLT', get=wiki) == 1


def test_nameplate_ignores_disambiguation_pages():
    wiki = FakeWiki(articles=['Ford Focus S', 'Ford Focus'], disambiguation=['Ford Focus S'])
    assert nameplate_length('Ford', 'Focus S', get=wiki) == 1


def test_nameplate_unknown_is_strict_two_words():
    assert nameplate_length('Hyundai', 'IONIQ 5 SE', get=FakeWiki()) == 2


def test_nameplate_uses_wikipedia_make_spelling():
    wiki = FakeWiki(articles=['Ram 1500'])
    assert nameplate_length('RAM', '1500 Rebel', get=wiki) == 1


# ------------------------------------------------------------- photo choice

def test_exact_year_photo_is_used():
    wiki = FakeWiki(articles=['BMW M2'], files={'2020 BMW M2': ['2020 BMW M2 Competition 1.jpg']})
    photo = find_photo('BMW', 'M2 Competition', 2020, get=wiki)
    assert (photo.year, photo.exact, photo.title) == (2020, True, '2020 BMW M2 Competition 1')
    assert photo.page_url == 'https://commons/2020 BMW M2 Competition 1.jpg'


def test_newer_generation_photo_is_never_used():
    # The bug this replaces: a 2020 M2 was shown with the 2023+ model's photo.
    wiki = FakeWiki(articles=['BMW M2'], files={'2023 BMW M2': ['2023 BMW M2 Coupe.jpg']})
    assert find_photo('BMW', 'M2 Competition', 2020, get=wiki) is None


def test_adjacent_year_is_used_and_marked_not_exact():
    wiki = FakeWiki(articles=['Ford Mustang'], files={'2017 Ford Mustang': ['2017 Ford Mustang GT front.jpg']})
    photo = find_photo('Ford', 'Mustang GT Premium', 2018, get=wiki)
    assert (photo.year, photo.exact) == (2017, False)


def test_exact_year_searched_first_and_search_stops_when_found():
    wiki = FakeWiki(articles=['BMW M2'], files={'2020 BMW M2': ['2020 BMW M2.jpg'],
                                                '2019 BMW M2': ['2019 BMW M2.jpg']})
    find_photo('BMW', 'M2 Competition', 2020, get=wiki)
    assert [c[1] for c in wiki.calls if c[0] == COMMONS_API] == ['intitle:"2020 BMW M2"']


def test_year_must_start_the_file_name():
    # Real Commons title: a 1966 Shelby photographed at a 2016 auction.
    wiki = FakeWiki(articles=['Ford Shelby'], files={
        '2016 Ford Shelby': ["Paris - RM Sotheby's 2016 - Ford Shelby GT350 - 1966 - 001.jpg"]})
    assert find_photo('Ford', 'Shelby GT350 Base', 2016, get=wiki) is None


def test_longer_nameplate_rejects_a_different_car():
    # Search phrase "2021 Jeep Grand Cherokee" can return Grand Wagoneer files too.
    wiki = FakeWiki(articles=['Jeep Grand Cherokee'], files={
        '2021 Jeep Grand Cherokee': ['2021 Jeep Grand Wagoneer front.jpg']})
    assert find_photo('Jeep', 'Grand Cherokee L Laredo', 2021, get=wiki) is None


def test_name_must_end_at_a_word_boundary():
    wiki = FakeWiki(articles=['Kia Niro'], files={'2021 Kia Niro': ['2021 Kia NiroEV concept.jpg']})
    assert find_photo('Kia', 'Niro EX', 2021, get=wiki) is None


def test_rear_interior_and_non_photo_files_are_skipped():
    wiki = FakeWiki(articles=['BMW M2'], files={'2020 BMW M2': [
        '2020 BMW M2 Competition rear.jpg', '2020 BMW M2 interior.jpg',
        '2020 BMW M2 logo.svg', '2020 BMW M2 Competition, front.jpg']})
    assert find_photo('BMW', 'M2 Competition', 2020, get=wiki).title == '2020 BMW M2 Competition, front'


def test_more_matching_trim_words_rank_higher_then_front_views():
    wiki = FakeWiki(articles=['Jeep Cherokee'], files={'2021 Jeep Cherokee': [
        '2021 Jeep Cherokee Limited front.jpg', '2021 Jeep Cherokee Latitude Lux.jpg',
        '2021 Jeep Cherokee Latitude front.jpg']})
    photo = find_photo('Jeep', 'Cherokee Latitude Lux', 2021, get=wiki)
    assert photo.title == '2021 Jeep Cherokee Latitude Lux'


def test_underscores_and_case_in_file_names_are_tolerated():
    wiki = FakeWiki(articles=['Ram 1500'], files={'2019 Ram 1500': ['2019_RAM_1500_Rebel.jpg']})
    assert find_photo('RAM', '1500 Rebel', 2019, get=wiki).exact


def test_no_photo_anywhere_returns_none():
    assert find_photo('Kaiser', 'Manhattan', 1953, get=FakeWiki(articles=['Kaiser Manhattan'])) is None


def test_lookup_failure_is_raised_not_hidden():
    def rate_limited(url, params):
        raise urllib.error.HTTPError(url, 429, 'Too Many Requests', {}, None)
    with pytest.raises(urllib.error.HTTPError):
        find_photo('BMW', 'M2 Competition', 2020, get=rate_limited)


# ------------------------------------------------------------- batching

from photos import TITLES_PER_REQUEST, nameplate_lengths


def test_nameplate_lengths_batches_titles_and_matches_single_lookups():
    pairs = [('Jeep', f'Model{i} Trim') for i in range(40)] + [('Jeep', 'Grand Cherokee L'), ('Jeep', 'Cherokee Lux')]
    wiki = FakeWiki(articles=['Jeep Grand Cherokee', 'Jeep Cherokee'] + [f'Jeep Model{i}' for i in range(40)])
    result = nameplate_lengths(pairs, get=wiki)
    assert result[('Jeep', 'Grand Cherokee L')] == 2 and result[('Jeep', 'Cherokee Lux')] == 1
    assert all(result[('Jeep', f'Model{i} Trim')] == 1 for i in range(40))
    wiki_calls = [c for c in wiki.calls if c[0] == WIKIPEDIA_API]
    assert all(len(c[1].split('|')) <= TITLES_PER_REQUEST for c in wiki_calls)
    assert len(wiki_calls) == 2  # 84 candidate titles -> 2 requests, not 42


def test_precomputed_nameplate_skips_wikipedia():
    wiki = FakeWiki(files={'2020 BMW M2': ['2020 BMW M2 Competition 1.jpg']})
    assert find_photo('BMW', 'M2 Competition', 2020, get=wiki, nameplate_n=1).exact
    assert not [c for c in wiki.calls if c[0] == WIKIPEDIA_API]


# ------------------------------------------------------------- different cars sharing a name

@pytest.mark.parametrize('make, model, year, article, phrase, wrong_file', [
    # Real trial-build mistake: AMG EQE matched an AMG GT photo via the "AMG" article.
    ('Mercedes-Benz', 'AMG EQE Base', 2024, 'Mercedes-Benz AMG', '2024 Mercedes-Benz AMG',
     '2024 Mercedes-Benz AMG GT front.jpg'),
    ('Ford', 'Mustang GT Premium', 2021, 'Ford Mustang', '2021 Ford Mustang', '2021 Ford Mustang Mach-E front.jpg'),
    ('Nissan', 'Rogue SV', 2020, 'Nissan Rogue', '2020 Nissan Rogue', '2020 Nissan Rogue Sport SL.jpg'),
    ('Land Rover', 'Range Rover HSE', 2019, 'Land Rover Range Rover', '2019 Land Rover Range Rover',
     '2019 Land Rover Range Rover Evoque.jpg'),
    ('Toyota', 'Prius Two', 2014, 'Toyota Prius', '2014 Toyota Prius', '2014 Toyota Prius c One.jpg'),
    ('Ford', 'Bronco Badlands', 2022, 'Ford Bronco', '2022 Ford Bronco', '2022 Ford Bronco Sport Badlands.jpg'),
    # Real mismatches found in the built index (titles are real Commons files):
    ('Buick', 'Encore Preferred', 2021, 'Buick Encore', '2021 Buick Encore',
     '2021 Buick Encore GX Select AWD in Burnished Bronze metallic, front left.jpg'),
    ('Audi', 'RS 5 2.9T', 2021, 'Audi RS', '2021 Audi RS', '2021 Audi RS e-tron GT.jpg'),
    ('Hyundai', 'Elantra HEV Blue', 2025, 'Hyundai Elantra', '2025 Hyundai Elantra',
     '2025 Hyundai Elantra N, front left, 03-29-2026.jpg'),
    ('Audi', 'A6 45 Premium', 2024, 'Audi A6', '2024 Audi A6', '2024 Audi A6 Avant C8 IMG 0135.jpg'),
    ('Volkswagen', 'Arteon 2.0T SEL R-Line', 2022, 'Volkswagen Arteon', '2022 Volkswagen Arteon',
     '2022 Volkswagen Arteon Shooting Brake R-Line TSI.jpg'),
    ('RAM', '1500 Big Horn', 2023, 'Ram 1500', '2023 RAM 1500',
     '2023 Ram 1500 TRX Havoc Edition in Baja Yellow Clearcoat, Front Left, 04-30-2023.jpg'),
    ('Dodge', 'Challenger GT', 2023, 'Dodge Challenger', '2023 Dodge Challenger',
     '2023 Dodge Challenger SRT Demon 170, orange, front right side.jpg'),
])
def test_different_car_sharing_the_nameplate_is_rejected(make, model, year, article, phrase, wrong_file):
    wiki = FakeWiki(articles=[article], files={phrase: [wrong_file]})
    assert find_photo(make, model, year, get=wiki) is None


def test_submodel_listing_accepts_its_own_submodel_photo():
    wiki = FakeWiki(articles=['Land Rover Range Rover'], files={
        '2019 Land Rover Range Rover': ['2019 Land Rover Range Rover Evoque.jpg',
                                        '2019 Land Rover Range Rover Sport HSE.jpg']})
    photo = find_photo('Land Rover', 'Range Rover Sport HSE', 2019, get=wiki)
    assert photo.title == '2019 Land Rover Range Rover Sport HSE'


def test_amg_needs_two_words():
    wiki = FakeWiki(articles=['Mercedes-Benz AMG'], files={
        '2024 Mercedes-Benz AMG GT': ['2024 Mercedes-Benz AMG GT 63 front.jpg']})
    assert nameplate_length('Mercedes-Benz', 'AMG GT 63', get=wiki) == 2
    assert find_photo('Mercedes-Benz', 'AMG GT 63', 2024, get=wiki).exact


def test_api_error_in_response_body_is_raised_as_api_error(monkeypatch):
    import io, json, photos

    class Response(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    body = {'error': {'code': 'search-error', 'info': 'Search is currently too busy. Please try again later.'}}
    monkeypatch.setattr(photos.urllib.request, 'urlopen', lambda *a, **k: Response(json.dumps(body).encode()))
    with pytest.raises(photos.ApiError) as excinfo:
        photos.api_get(COMMONS_API, {'action': 'query'})
    assert 'too busy' in excinfo.value.info


@pytest.mark.parametrize('title', ['2021 Kia Seltos S AWD, rear6.21.20', '2019 Lexus UX rearview',
                                   '2020 Kia Seltos interior'])
def test_rear_and_detail_shots_rejected_even_with_glued_dates(title):
    assert NOT_A_CAR_SHOT.search(title)


@pytest.mark.parametrize('title', ['2021 Kia Seltos S AWD, front 6.21.20', '2007 Chevrolet Uplander LT Extended Wheelbase',
                                   '2019 Volvo V60 Polestar Engineered', '2023 Rimac Nevera'])
def test_ordinary_titles_not_rejected(title):
    assert not NOT_A_CAR_SHOT.search(title)


def test_performance_variant_listing_accepts_its_own_photo():
    wiki = FakeWiki(articles=['Hyundai Elantra'], files={
        '2025 Hyundai Elantra': ['2025 Hyundai Elantra N, front left, 03-29-2026.jpg']})
    assert find_photo('Hyundai', 'Elantra N', 2025, get=wiki).title.startswith('2025 Hyundai Elantra N')


def test_halo_listing_accepts_its_own_photo():
    wiki = FakeWiki(articles=['Ford F-150'], files={
        '2022 Ford F-150': ['2022 Ford F-150 Raptor front.jpg', '2022 Ford F-150 XLT front.jpg']})
    assert find_photo('Ford', 'F-150 Raptor', 2022, get=wiki).title == '2022 Ford F-150 Raptor front'
    assert find_photo('Ford', 'F-150 Lariat', 2022, get=wiki).title == '2022 Ford F-150 XLT front'


def test_n_line_photo_is_fine_for_a_regular_trim():
    wiki = FakeWiki(articles=['Hyundai Kona'], files={
        '2022 Hyundai Kona': ['2022 Hyundai Kona N Line front.jpg']})
    assert find_photo('Hyundai', 'Kona SEL', 2022, get=wiki).title == '2022 Hyundai Kona N Line front'


def test_body_style_word_later_in_title_is_rejected():
    wiki = FakeWiki(articles=['Volkswagen Arteon'], files={
        '2022 Volkswagen Arteon': ['2022 Volkswagen Arteon R-Line Shooting Break.jpg']})
    assert find_photo('Volkswagen', 'Arteon 2.0T SEL R-Line', 2022, get=wiki) is None


def test_audi_rs_needs_two_words():
    wiki = FakeWiki(articles=['Audi RS'], files={
        '2021 Audi RS': ['2021 Audi RS e-tron GT.jpg', '2020 Audi RS Q8 Front.jpg'],
        '2021 Audi RS 5': ['2021 Audi RS 5 Sportback front.jpg']})
    assert nameplate_length('Audi', 'RS 5 2.9T', get=wiki) == 2
    assert find_photo('Audi', 'RS 5 2.9T', 2021, get=wiki).title == '2021 Audi RS 5 Sportback front'
