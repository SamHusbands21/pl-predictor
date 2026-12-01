"""
FotMob team xG for finished PL matches — gap-fill when Understat is missing a match.

FotMob xG comes from Opta's model (close to Understat's, not identical), so it is
only used for matches Understat does not have. Unofficial API: best-effort.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src.collect.fotmob_squad import LEAGUE_URLS, MATCH_URLS, _get
from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)

PL_LEAGUE_ID = 47
CACHE_PATH = Path(__file__).parents[2] / "data" / "raw" / "fotmob_xg.json"
COLUMNS = ["date", "home_team", "away_team", "xg_home", "xg_away"]


def _load_cache() -> dict:
    if CACHE_PATH.exists():
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=1)


def _team(side: dict) -> str:
    return canonical_team_name(side.get("shortName") or side.get("name"))


def _match_xg(match_id: str) -> tuple[float, float] | None:
    data = _get(MATCH_URLS, {"matchId": match_id})
    if not data:
        return None
    try:
        groups = data["content"]["stats"]["Periods"]["All"]["stats"]
    except (KeyError, TypeError):
        return None
    for group in groups:
        for stat in group.get("stats") or []:
            if stat.get("key") != "expected_goals":
                continue
            raw = stat.get("rawStats") or []
            if len(raw) == 2 and all(isinstance(r, dict) and r.get("value") is not None for r in raw):
                return float(raw[0]["value"]), float(raw[1]["value"])
    return None


def _finished_matches() -> list[dict]:
    league = _get(LEAGUE_URLS, {"id": PL_LEAGUE_ID})
    if not league:
        logger.warning("  FotMob league data unavailable; no xG gap-fill.")
        return []
    matches = (league.get("fixtures") or {}).get("allMatches") or []
    out = []
    for m in matches:
        status = m.get("status") or {}
        if not status.get("finished") or status.get("cancelled"):
            continue
        out.append({
            "id": str(m.get("id")),
            "date": pd.to_datetime(status.get("utcTime")).tz_convert(None).normalize(),
            "home_team": _team(m.get("home") or {}),
            "away_team": _team(m.get("away") or {}),
        })
    return out


def gap_fill_xg(played: pd.DataFrame, have: pd.DataFrame) -> pd.DataFrame:
    """
    FotMob xG for current-season matches in ``played`` that ``have`` lacks.

    Both frames use date / home_team / away_team. Matching tolerates a one-day
    date offset (UTC kickoff vs UK date). Returns COLUMNS plus ``xg_source``.
    """
    if played.empty:
        return pd.DataFrame(columns=COLUMNS + ["xg_source"])

    have_keys = set()
    for _, r in have.iterrows():
        d = pd.Timestamp(r["date"]).normalize()
        for off in (-1, 0, 1):
            have_keys.add((d + pd.Timedelta(days=off), r["home_team"], r["away_team"]))
    missing = [
        (pd.Timestamp(r["date"]).normalize(), r["home_team"], r["away_team"])
        for _, r in played.iterrows()
        if (pd.Timestamp(r["date"]).normalize(), r["home_team"], r["away_team"]) not in have_keys
    ]
    if not missing:
        return pd.DataFrame(columns=COLUMNS + ["xg_source"])

    finished = _finished_matches()
    by_pair = {}
    for m in finished:
        by_pair.setdefault((m["home_team"], m["away_team"]), []).append(m)

    cache = _load_cache()
    rows, fetched = [], 0
    for date, home, away in missing:
        cands = [
            m for m in by_pair.get((home, away), [])
            if abs((m["date"] - date).days) <= 1
        ]
        if not cands:
            continue
        mid = cands[0]["id"]
        if mid not in cache:
            xg = _match_xg(mid)
            if xg is None:
                continue
            cache[mid] = {"xg_home": xg[0], "xg_away": xg[1]}
            fetched += 1
        rows.append({
            "date": date, "home_team": home, "away_team": away,
            "xg_home": cache[mid]["xg_home"], "xg_away": cache[mid]["xg_away"],
            "xg_source": "fotmob",
        })
    if fetched:
        _save_cache(cache)
    logger.info(
        f"  FotMob xG gap-fill: {len(rows)}/{len(missing)} missing matches filled "
        f"({fetched} newly fetched)"
    )
    return pd.DataFrame(rows, columns=COLUMNS + ["xg_source"])
