"""Tests for the Wikipedia photo lookup. No network: `fetch` is replaced by a fake."""
import urllib.error

import pytest

import photos
from photos import candidate_titles, fetch_summary, find_photo


def article(title, image='https://img/x.jpg', type_='standard'):
    summary = {'type': type_, 'title': title,
               'content_urls': {'desktop': {'page': f'https://en.wikipedia.org/wiki/{title}'}}}
    if image:
        summary['thumbnail'] = {'source': image}
    return summary


@pytest.mark.parametrize('make, model, expected', [
    ('Jeep', 'Cherokee Latitude Lux', ['Jeep Cherokee Latitude', 'Jeep Cherokee']),
    ('Hyundai', 'Venue', ['Hyundai Venue']),
    ('RAM', '1500 Rebel', ['Ram 1500 Rebel', 'Ram 1500']),
    ('smart', 'fortwo pure', ['Smart fortwo pure', 'Smart fortwo']),
    ('Land Rover', 'Range Rover Sport HSE', ['Land Rover Range Rover', 'Land Rover Range']),
])
def test_candidate_titles_most_specific_first(make, model, expected):
    assert candidate_titles(make, model) == expected


def test_specific_article_wins_over_general():
    pages = {'Toyota Grand Highlander': article('Toyota Grand Highlander', 'https://img/gh.jpg'),
             'Toyota Grand': article('Toyota Grand', 'https://img/wrong.jpg')}
    photo = find_photo('Toyota', 'Grand Highlander MAX Platinum', fetch=pages.get)
    assert photo.image_url == 'https://img/gh.jpg'
    assert photo.page_title == 'Toyota Grand Highlander'


def test_falls_back_when_specific_article_missing():
    pages = {'Jeep Cherokee': article('Jeep Cherokee', 'https://img/c.jpg')}
    assert find_photo('Jeep', 'Cherokee Latitude Lux', fetch=pages.get).image_url == 'https://img/c.jpg'


def test_skips_disambiguation_and_imageless_pages():
    pages = {'Ford Focus S': article('Ford Focus S', type_='disambiguation'),
             'Ford Focus': article('Ford Focus', image=None)}
    assert find_photo('Ford', 'Focus S', fetch=pages.get) is None


def test_no_article_returns_none():
    assert find_photo('Kaiser', 'Manhattan', fetch=lambda t: None) is None


def test_lookup_failure_is_raised_not_hidden():
    def broken(title):
        raise urllib.error.URLError('no network')
    with pytest.raises(urllib.error.URLError):
        find_photo('Jeep', 'Cherokee', fetch=broken)


def _http_error(code):
    return urllib.error.HTTPError('u', code, 'msg', {}, None)


def test_fetch_summary_maps_404_to_none(monkeypatch):
    def raise_404(*a, **k):
        raise _http_error(404)
    monkeypatch.setattr(photos.urllib.request, 'urlopen', raise_404)
    assert fetch_summary('Nope Car') is None


def test_fetch_summary_raises_on_server_error(monkeypatch):
    def raise_503(*a, **k):
        raise _http_error(503)
    monkeypatch.setattr(photos.urllib.request, 'urlopen', raise_503)
    with pytest.raises(urllib.error.HTTPError):
        fetch_summary('Jeep Cherokee')
