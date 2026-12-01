"""
FotMob team xG for finished PL matches — gap-fill when Understat is missing a match.

FotMob xG comes from Opta's model (close to Understat's, not identical), so it is
only used for matches Understat does not have. Data comes from FotMob's public
pages (see fotmob_client): best-effort.

FotMob xG runs ~9% below Understat's, and the models are trained on Understat
xG, so gap-filled values are mapped onto Understat's scale (``to_understat_scale``).
The cache keeps raw FotMob values.

Cache entries are keyed by FotMob match id and carry date/home/away, so when
FotMob is unreachable the gap-fill still serves previously fetched xG instead
of leaving those matches without xG.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src.collect import fotmob_client
from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)

PL_LEAGUE_ID = 47
CACHE_PATH = Path(__file__).parents[2] / "data" / "raw" / "fotmob_xg.json"
COLUMNS = ["date", "home_team", "away_team", "xg_home", "xg_away"]

# Understat xG ~= SLOPE * FotMob xG + INTERCEPT. OLS over 468 PL matches with
# both sources (all of 2025/26, 2026/27 to 31 Oct 2026; 936 team-match values).
# corr 0.92. Fit on 2025/26 only and tested on 2026/27, it cut the bias from
# -0.150 to -0.018 xG per team-match and the MAE from 0.261 to 0.235.
UNDERSTAT_SLOPE = 1.018
UNDERSTAT_INTERCEPT = 0.109


def to_understat_scale(xg: float) -> float:
    """Map a FotMob team xG onto Understat's scale (0 stays 0: no shots)."""
    if xg <= 0:
        return 0.0
    return round(UNDERSTAT_SLOPE * xg + UNDERSTAT_INTERCEPT, 3)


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
    data = fotmob_client.match_details(match_id)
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
    league = fotmob_client.league(PL_LEAGUE_ID)
    if not league:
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


def _meta(m: dict) -> dict:
    return {
        "date": pd.Timestamp(m["date"]).strftime("%Y-%m-%d"),
        "home_team": m["home_team"],
        "away_team": m["away_team"],
    }


def _cached_matches(cache: dict) -> list[dict]:
    """Finished-match index rebuilt from cache entries that carry metadata."""
    out = []
    for mid, e in cache.items():
        if not {"date", "home_team", "away_team"} <= e.keys():
            continue
        out.append({
            "id": mid,
            "date": pd.Timestamp(e["date"]).normalize(),
            "home_team": e["home_team"],
            "away_team": e["away_team"],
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

    cache = _load_cache()
    finished = _finished_matches()
    live = bool(finished)
    backfilled = 0
    if live:
        # Backfill match metadata so these entries remain usable offline.
        for m in finished:
            entry = cache.get(m["id"])
            if entry is not None and "date" not in entry:
                entry.update(_meta(m))
                backfilled += 1
    else:
        finished = _cached_matches(cache)
        logger.warning(
            "  FotMob league data unavailable; gap-filling from cached FotMob xG "
            f"only ({len(finished)} cached matches)."
        )
    by_pair = {}
    for m in finished:
        by_pair.setdefault((m["home_team"], m["away_team"]), []).append(m)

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
            xg = _match_xg(mid) if live else None
            if xg is None:
                continue
            cache[mid] = {"xg_home": xg[0], "xg_away": xg[1], **_meta(cands[0])}
            fetched += 1
        rows.append({
            "date": date, "home_team": home, "away_team": away,
            "xg_home": to_understat_scale(cache[mid]["xg_home"]),
            "xg_away": to_understat_scale(cache[mid]["xg_away"]),
            "xg_source": "fotmob",
        })
    if fetched or backfilled:
        _save_cache(cache)
    logger.info(
        f"  FotMob xG gap-fill: {len(rows)}/{len(missing)} missing matches filled "
        f"({fetched} newly fetched{'' if live else '; cache only'}; "
        "rescaled to Understat xG)"
    )
    return pd.DataFrame(rows, columns=COLUMNS + ["xg_source"])
