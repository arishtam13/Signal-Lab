"""A small, polite EDGAR client: declared User-Agent, rate limit, retries, on-disk cache."""
import hashlib
import json
import time

import requests

from config import CACHE, SECONDS_BETWEEN_REQUESTS, USER_AGENT, check_user_agent

_session = None
_last_request = 0.0


def _get_session():
    global _session
    if _session is None:
        check_user_agent()
        _session = requests.Session()
        _session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return _session


def fetch(url, retries=4):
    """Return the response body as text, waiting between requests and backing off on 429/5xx."""
    global _last_request
    session = _get_session()
    for attempt in range(retries):
        wait = SECONDS_BETWEEN_REQUESTS - (time.time() - _last_request)
        if wait > 0:
            time.sleep(wait)
        _last_request = time.time()
        resp = session.get(url, timeout=30)
        if resp.status_code == 200:
            return resp.text
        if resp.status_code in (429, 500, 502, 503, 504):
            time.sleep(2 ** attempt * 5)  # 5s, 10s, 20s, 40s
            continue
        resp.raise_for_status()
    raise RuntimeError(f"Gave up on {url} after {retries} tries")


def fetch_cached(url):
    """Fetch once, then read from data/cache on every later run."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".txt")
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = fetch(url)
    path.write_text(text, encoding="utf-8")
    return text


def fetch_json(url, cached=True):
    return json.loads(fetch_cached(url) if cached else fetch(url))
