"""
Fotmob lineups and injury lists for live fixture cards.

Unofficial API — every call is best-effort. A 404 must not fail the pipeline.
"""

from __future__ import annotations

import logging

import requests

from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
LEAGUE_URLS = (
    "https://www.fotmob.com/api/leagues",
    "https://www.fotmob.com/api/data/leagues",
    "https://data.fotmob.com/api/leagues",
)
TEAM_URLS = (
    "https://www.fotmob.com/api/teams",
    "https://www.fotmob.com/api/data/teams",
    "https://data.fotmob.com/api/teams",
)
MATCH_URLS = (
    "https://www.fotmob.com/api/matchDetails",
    "https://www.fotmob.com/api/data/matchDetails",
    "https://data.fotmob.com/api/matchDetails",
)


def _get(urls: tuple[str, ...], params: dict) -> dict | None:
    for url in urls:
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=15)
            if resp.status_code != 200:
                continue
            data = resp.json()
            if isinstance(data, dict) and data:
                return data
        except Exception:
            continue
    return None


def _empty_side() -> dict:
    return {"lineup_status": "unavailable", "lineup": [], "injuries": []}


def _obj_name(item) -> str:
    if isinstance(item, str):
        return item
    if not isinstance(item, dict):
        return ""
    player = item.get("player")
    if isinstance(player, dict):
        return str(player.get("name") or player.get("playerName") or "")
    if isinstance(player, str):
        return player
    return str(item.get("name") or item.get("playerName") or item.get("lastName") or "")


def _table_rows(league: dict) -> list:
    raw = league.get("table")
    data = {}
    if isinstance(raw, list) and raw:
        first = raw[0]
        data = first.get("data") if isinstance(first, dict) else {}
    elif isinstance(raw, dict):
        data = raw.get("data") or raw
    if not isinstance(data, dict):
        return []
    inner = data.get("table") or data.get("all") or []
    if isinstance(inner, dict):
        inner = inner.get("all") or inner.get("table") or []
    return inner if isinstance(inner, list) else []


def _parse_injuries(team_payload: dict | None) -> list[dict]:
    if not team_payload or not isinstance(team_payload, dict):
        return []
    injuries = []
    squad = (
        team_payload.get("squad")
        or team_payload.get("squads")
        or {}
    )
    buckets = []
    if isinstance(squad, dict):
        for key in ("injury", "injuries", "unavailable", "sidelined"):
            if key in squad and isinstance(squad[key], list):
                buckets.extend(squad[key])
    for key in ("injuries", "unavailablePlayers", "sidelined"):
        val = team_payload.get(key)
        if isinstance(val, list):
            buckets.extend(val)
    details = team_payload.get("details") or {}
    if isinstance(details, dict):
        for key in ("injuries", "unavailable"):
            if isinstance(details.get(key), list):
                buckets.extend(details[key])
    overview = team_payload.get("overview") or {}
    if isinstance(overview, dict):
        stats = overview.get("lastLineupStats") or {}
        if isinstance(stats, dict) and isinstance(stats.get("unavailable"), list):
            buckets.extend(stats["unavailable"])

    seen = set()
    for item in buckets:
        name = _obj_name(item)
        if not name or name in seen:
            continue
        seen.add(name)
        reason = ""
        if isinstance(item, dict):
            unav = item.get("unavailability") if isinstance(item.get("unavailability"), dict) else {}
            reason = (
                item.get("reason")
                or item.get("injury")
                or item.get("description")
                or unav.get("expectedReturn")
                or unav.get("type")
                or ""
            )
        injuries.append({"name": name, "reason": str(reason)})
    return injuries


def _parse_lineup(match_payload: dict | None, side: str) -> tuple[str, list[str]]:
    if not match_payload:
        return "unavailable", []
    content = match_payload.get("content") or match_payload
    lineup = content.get("lineup") or content.get("lineups") or {}
    if not isinstance(lineup, dict):
        return "unavailable", []
    home_away = lineup.get(side) or lineup.get("home" if side == "homeTeam" else "away")
    # newer shape: lineup.homeTeam / awayTeam
    if home_away is None:
        home_away = lineup.get("homeTeam" if side == "home" else "awayTeam")
    if not isinstance(home_away, dict):
        return "unavailable", []
    confirmed = bool(lineup.get("confirmed") or home_away.get("confirmed"))
    players = []
    starters = home_away.get("starters") or home_away.get("startXI") or []
    if not starters and isinstance(home_away.get("players"), list):
        starters = [p for p in home_away["players"] if p.get("positionId") or p.get("isStarter")]
    for p in starters:
        name = _obj_name(p)
        if name:
            players.append(name)
    if not players:
        return "unavailable", []
    return ("confirmed" if confirmed else "expected"), players[:11]


def attach_squads(fixtures: list[dict]) -> list[dict]:
    """
    Attach a squad block to each fixture. Never raises.
    """
    try:
        return _attach_squads_inner(fixtures)
    except Exception as exc:
        logger.warning(f"  Fotmob squad attach failed ({exc})")
        return [
            {**f, "squad": {"home": _empty_side(), "away": _empty_side()}}
            for f in fixtures
        ]


def _attach_squads_inner(fixtures: list[dict]) -> list[dict]:
    league = _get(LEAGUE_URLS, {"id": 47, "ccode3": "GBR"})
    team_ids: dict[str, int] = {}
    match_ids: dict[tuple[str, str], int] = {}
    if league:
        for row in _table_rows(league):
            if not isinstance(row, dict):
                continue
            team = row.get("name") or row.get("shortName")
            if not team and isinstance(row.get("team"), dict):
                team = row["team"].get("name")
            tid = row.get("id")
            if tid is None and isinstance(row.get("team"), dict):
                tid = row["team"].get("id")
            if team and tid:
                team_ids[canonical_team_name(team)] = int(tid)
        matches = (league.get("fixtures") or {}).get("allMatches") or league.get("matches") or []
        if isinstance(matches, dict):
            matches = matches.get("allMatches") or []
        if not isinstance(matches, list):
            matches = []
        for m in matches:
            if not isinstance(m, dict):
                continue
            try:
                home_obj = m.get("home") if isinstance(m.get("home"), dict) else {}
                away_obj = m.get("away") if isinstance(m.get("away"), dict) else {}
                home = canonical_team_name(home_obj.get("name") or home_obj.get("shortName"))
                away = canonical_team_name(away_obj.get("name") or away_obj.get("shortName"))
                mid = m.get("id")
                if home and away and mid:
                    match_ids[(home, away)] = int(mid)
            except (TypeError, ValueError):
                continue

    injury_cache: dict[str, list[dict]] = {}

    def injuries_for(team: str) -> list[dict]:
        if team in injury_cache:
            return injury_cache[team]
        tid = team_ids.get(team)
        if not tid:
            injury_cache[team] = []
            return []
        payload = _get(TEAM_URLS, {"id": tid})
        injury_cache[team] = _parse_injuries(payload)
        return injury_cache[team]

    out = []
    for fixture in fixtures:
        try:
            home = canonical_team_name(fixture.get("home"))
            away = canonical_team_name(fixture.get("away"))
            mid = match_ids.get((home, away))
            match_payload = _get(MATCH_URLS, {"matchId": mid}) if mid else None
            h_status, h_xi = _parse_lineup(match_payload, "home")
            a_status, a_xi = _parse_lineup(match_payload, "away")
            fixture = {
                **fixture,
                "squad": {
                    "home": {
                        "lineup_status": h_status,
                        "lineup": h_xi,
                        "injuries": injuries_for(home),
                    },
                    "away": {
                        "lineup_status": a_status,
                        "lineup": a_xi,
                        "injuries": injuries_for(away),
                    },
                },
            }
        except Exception as exc:
            logger.warning(f"  Squad skip {fixture.get('home')} vs {fixture.get('away')}: {exc}")
            fixture = {
                **fixture,
                "squad": {"home": _empty_side(), "away": _empty_side()},
            }
        out.append(fixture)
    logger.info(f"  Fotmob squad payload attached ({len(team_ids)} teams, {len(match_ids)} fixtures).")
    return out
