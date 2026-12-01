"""
FA Cup, EFL Cup, and UEFA club calendars.

football-data.co.uk has no cup CSVs and Understat UEFA slugs 404.
TheSportsDB's free key truncates to 15 events. Fotmob league fixtures
cover 2014/15 onward (Conference from 2021/22). Missing cups must not
break the pipeline.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parents[2] / "data" / "raw" / "cups"
CACHE_PATH = RAW_DIR / "domestic_cups.json"

FOTMOB_URL = "https://www.fotmob.com/api/data/leagues"
# (code, fotmob league id, first season start year)
COMPETITIONS = (
    ("FAC", 132, 2014),
    ("ELC", 133, 2014),
    ("UCL", 42, 2014),
    ("UEL", 73, 2014),
    ("UECL", 10216, 2021),
)
UEFA_CODES = {"UCL", "UEL", "UECL"}


def _headers() -> dict:
    return {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _season_label(year: int) -> str:
    return f"{year}/{year + 1}"


def _parse_matches(payload: dict, competition: str) -> list[dict]:
    fixtures = (payload or {}).get("fixtures") or {}
    matches = fixtures.get("allMatches") or []
    rows = []
    for ev in matches:
        status = ev.get("status") or {}
        if not status.get("finished"):
            continue
        if status.get("cancelled"):
            continue
        utc = status.get("utcTime") or ""
        date_s = str(utc)[:10]
        if len(date_s) != 10:
            continue
        home = canonical_team_name((ev.get("home") or {}).get("name"))
        away = canonical_team_name((ev.get("away") or {}).get("name"))
        if not home or not away:
            continue
        rows.append({
            "date": date_s,
            "home_team": home,
            "away_team": away,
            "competition": competition,
        })
    return rows


def _fetch_season(league_id: int, year: int) -> list[dict]:
    try:
        resp = requests.get(
            FOTMOB_URL,
            params={"id": league_id, "season": _season_label(year)},
            headers=_headers(),
            timeout=30,
        )
        if resp.status_code != 200:
            logger.warning(f"  Fotmob cups {league_id} {year}: HTTP {resp.status_code}")
            return []
        data = resp.json()
        return data if isinstance(data, dict) else []
    except Exception as exc:
        logger.warning(f"  Fotmob cups fetch failed id={league_id} {year}: {exc}")
        return []


def download_all(force: bool = False) -> pd.DataFrame:
    """
    Return FA Cup, EFL Cup, and UEFA club dates. Uses cache unless force=True.
    Always tries to refresh the current season and merge into the cache.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cached: list[dict] = []
    if CACHE_PATH.exists() and not force:
        with open(CACHE_PATH, encoding="utf-8") as f:
            cached = json.load(f)

    current = date.today().year if date.today().month >= 7 else date.today().year - 1
    years = list(range(2014, current + 1))

    have = {(r.get("date"), r.get("home_team"), r.get("away_team"), r.get("competition"))
            for r in cached}
    added = 0
    # Refresh current + last season always; backfill older years if cache is thin
    refresh_years = {current, current - 1}
    if len(cached) < 2000:
        refresh_years = set(years)

    for code, league_id, first_year in COMPETITIONS:
        for year in years:
            if year < first_year:
                continue
            if year not in refresh_years and cached:
                continue
            payload = _fetch_season(league_id, year)
            time.sleep(0.25)
            if not payload:
                continue
            for row in _parse_matches(payload, code):
                key = (row["date"], row["home_team"], row["away_team"], row["competition"])
                if key in have:
                    continue
                cached.append(row)
                have.add(key)
                added += 1

    if added:
        with open(CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump(cached, f)
        logger.info(f"  Cup/UEFA calendar: cached {len(cached)} ties (+{added} new)")
    else:
        logger.info(f"  Cup/UEFA calendar: {len(cached)} cached ties")

    if not cached:
        return pd.DataFrame(columns=["date", "home_team", "away_team", "competition"])

    df = pd.DataFrame(cached)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def europe_from_cache(df: pd.DataFrame | None = None) -> pd.DataFrame:
    if df is None:
        df = load_cached()
    if df.empty or "competition" not in df.columns:
        return pd.DataFrame(columns=["date", "home_team", "away_team", "competition"])
    return df[df["competition"].isin(UEFA_CODES)].copy()


def load_cached() -> pd.DataFrame:
    if not CACHE_PATH.exists():
        return pd.DataFrame(columns=["date", "home_team", "away_team", "competition"])
    with open(CACHE_PATH, encoding="utf-8") as f:
        cached = json.load(f)
    if not cached:
        return pd.DataFrame(columns=["date", "home_team", "away_team", "competition"])
    df = pd.DataFrame(cached)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)
