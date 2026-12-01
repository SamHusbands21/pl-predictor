"""
FotMob data via its public, server-rendered web pages.

Since 2026-12 FotMob's JSON API (``/api/data/*``) rejects requests without a
signed ``x-mas`` header that only its own web client generates, and robots.txt
disallows ``/api/*`` for general crawlers. The public pages (``/leagues/...``,
``/match/...``, ``/teams/...``) are allowed and embed the same payloads in the
Next.js ``__NEXT_DATA__`` script, so we read those instead.

Every call is best-effort: failures return ``None`` and must not break the
pipeline. Requests are spaced out to stay polite.
"""

from __future__ import annotations

import json
import logging
import re
import time

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://www.fotmob.com"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-GB,en;q=0.9",
}
MIN_INTERVAL_S = 0.5
_NEXT_DATA = re.compile(
    r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', re.S
)

_session = requests.Session()
_session.headers.update(HEADERS)
_last_request = 0.0


def page_props(path: str, params: dict | None = None, timeout: int = 30) -> dict | None:
    """``props.pageProps`` of a FotMob page, or None on any failure."""
    global _last_request
    wait = MIN_INTERVAL_S - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    try:
        resp = _session.get(BASE_URL + path, params=params, timeout=timeout)
        _last_request = time.monotonic()
        if resp.status_code != 200:
            logger.debug(f"  FotMob {path}: HTTP {resp.status_code}")
            return None
        m = _NEXT_DATA.search(resp.text)
        if not m:
            logger.debug(f"  FotMob {path}: no __NEXT_DATA__")
            return None
        props = json.loads(m.group(1)).get("props", {}).get("pageProps")
        return props if isinstance(props, dict) and props else None
    except Exception as exc:
        _last_request = time.monotonic()
        logger.debug(f"  FotMob {path}: {exc}")
        return None


def league(league_id: int, season: str | None = None) -> dict | None:
    """
    League payload (``details``, ``table``, ``fixtures.allMatches``...), same
    shape as the old ``/api/leagues`` response. ``season`` like ``"2025/2026"``.
    The slug is ignored by FotMob (it redirects to the canonical one).
    """
    params = {"season": season} if season else None
    props = page_props(f"/leagues/{int(league_id)}/overview/league", params)
    if not props or "fixtures" not in props:
        return None
    return props


def match_details(match_id) -> dict | None:
    """Match payload (``general``, ``header``, ``content.stats``, ``content.lineup``)."""
    props = page_props(f"/match/{int(match_id)}")
    if not props or "content" not in props:
        return None
    return props


def team(team_id) -> dict | None:
    """Team payload (``squad``, ``overview``...), same shape as old ``/api/teams``."""
    tid = int(team_id)
    props = page_props(f"/teams/{tid}/overview/team")
    if not props:
        return None
    fallback = props.get("fallback") or {}
    data = fallback.get(f"team-{tid}")
    if isinstance(data, dict) and data:
        return data
    return props if "squad" in props else None
