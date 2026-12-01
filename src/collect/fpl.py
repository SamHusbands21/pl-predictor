"""
Fantasy Premier League bootstrap snapshots for first-teamer injury counts.

Live: official bootstrap-static.
History: optional Wayback monthly snapshots from 2016/17. Earlier seasons stay 0.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parents[2] / "data" / "raw" / "fpl"
BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
WAYBACK_CDX = "https://web.archive.org/cdx/search/cdx"
MIN_MINUTES = 500
TOP_COST = 15
KEY_TOP_COST = 5
INJURED = {"i", "n"}
DOUBT = {"d"}

FPL_TEAM_MAP = {
    "Arsenal": "Arsenal",
    "Aston Villa": "Aston Villa",
    "Bournemouth": "Bournemouth",
    "Brentford": "Brentford",
    "Brighton": "Brighton",
    "Burnley": "Burnley",
    "Chelsea": "Chelsea",
    "Crystal Palace": "Crystal Palace",
    "Everton": "Everton",
    "Fulham": "Fulham",
    "Ipswich": "Ipswich",
    "Leeds": "Leeds",
    "Leicester": "Leicester",
    "Liverpool": "Liverpool",
    "Luton": "Luton",
    "Man City": "Man City",
    "Man Utd": "Man United",
    "Newcastle": "Newcastle",
    "Nott'm Forest": "Nott'm Forest",
    "Nottingham Forest": "Nott'm Forest",
    "Forest": "Nott'm Forest",
    "Sheffield Utd": "Sheffield United",
    "Southampton": "Southampton",
    "Spurs": "Tottenham",
    "Sunderland": "Sunderland",
    "West Ham": "West Ham",
    "Wolves": "Wolves",
    "Hull": "Hull",
    "Coventry": "Coventry",
}


def _headers() -> dict:
    return {"User-Agent": "Mozilla/5.0 (research; pl-predictor)"}


def _snapshot_path(day: date) -> Path:
    return RAW_DIR / f"{day.isoformat()}.json"


def fetch_live() -> dict | None:
    try:
        resp = requests.get(BOOTSTRAP_URL, headers=_headers(), timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as exc:
        logger.warning(f"  FPL bootstrap failed: {exc}")
        return None


def save_snapshot(payload: dict, day: date | None = None) -> Path | None:
    if not payload:
        return None
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    day = day or date.today()
    path = _snapshot_path(day)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    return path


def injury_counts_from_bootstrap(payload: dict) -> dict[str, dict[str, int]]:
    """team -> {inj, doubt, key_out} counts of first-teamers."""
    teams = {t["id"]: canonical_team_name(FPL_TEAM_MAP.get(t["name"], t["name"]))
             for t in payload.get("teams") or []}
    players = payload.get("elements") or []
    by_team: dict[int, list[dict]] = {}
    for p in players:
        by_team.setdefault(p.get("team"), []).append(p)

    out: dict[str, dict[str, int]] = {}
    for tid, squad in by_team.items():
        name = teams.get(tid)
        if not name:
            continue
        ranked = sorted(squad, key=lambda p: p.get("now_cost") or 0, reverse=True)
        top_ids = {p["id"] for p in ranked[:TOP_COST]}
        key_ids = {p["id"] for p in ranked[:KEY_TOP_COST]}
        inj = doubt = key_out = 0
        for p in squad:
            minutes = p.get("minutes") or 0
            status = (p.get("status") or "a").lower()
            is_key = p.get("id") in key_ids or minutes >= MIN_MINUTES
            if is_key and status in INJURED:
                key_out = 1
            if minutes < MIN_MINUTES and p.get("id") not in top_ids:
                continue
            if status in INJURED:
                inj += 1
            elif status in DOUBT:
                doubt += 1
        out[name] = {"inj": inj, "doubt": doubt, "key_out": key_out}
    return out


def _wayback_closest(stamp_prefix: str) -> dict | None:
    try:
        resp = requests.get(
            WAYBACK_CDX,
            params={
                "url": BOOTSTRAP_URL,
                "output": "json",
                "fl": "timestamp,original",
                "filter": "statuscode:200",
                "from": stamp_prefix,
                "to": stamp_prefix + "31",
                "limit": 1,
            },
            headers=_headers(),
            timeout=30,
        )
        resp.raise_for_status()
        rows = resp.json()
        if not isinstance(rows, list) or len(rows) < 2:
            return None
        ts = rows[1][0]
        archive = f"https://web.archive.org/web/{ts}id_/{BOOTSTRAP_URL}"
        raw = requests.get(archive, headers=_headers(), timeout=45)
        raw.raise_for_status()
        return raw.json()
    except Exception as exc:
        logger.warning(f"  Wayback FPL {stamp_prefix}: {exc}")
        return None


VAASTAV_RAW = (
    "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
)


def _vaastav_season_label(year: int) -> str:
    return f"{year}-{str(year + 1)[2:]}"


def _fetch_csv(url: str) -> pd.DataFrame | None:
    try:
        resp = requests.get(url, headers=_headers(), timeout=45)
        resp.raise_for_status()
        from io import StringIO
        return pd.read_csv(StringIO(resp.text))
    except Exception as exc:
        logger.warning(f"  vaastav fetch failed {url}: {exc}")
        return None


def backfill_vaastav(start_year: int = 2016, force: bool = False) -> int:
    """
    One end-of-season snapshot per year from vaastav players_raw (has status).
    Dated 15 May of the closing year so it cannot leak into that season's matches.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    current = today.year if today.month >= 7 else today.year - 1
    written = 0
    for year in range(start_year, current):
        day = date(year + 1, 5, 15)
        path = _snapshot_path(day)
        if path.exists() and not force:
            continue
        label = _vaastav_season_label(year)
        players = _fetch_csv(f"{VAASTAV_RAW}/{label}/players_raw.csv")
        teams = _fetch_csv(f"{VAASTAV_RAW}/{label}/teams.csv")
        time.sleep(0.15)
        if players is None or teams is None or "status" not in players.columns:
            continue
        team_name_col = "name" if "name" in teams.columns else None
        if team_name_col is None:
            continue
        payload = {
            "teams": [
                {"id": int(r["id"]), "name": str(r[team_name_col])}
                for _, r in teams.iterrows()
                if pd.notna(r.get("id"))
            ],
            "elements": [
                {
                    "id": int(r["id"]) if pd.notna(r.get("id")) else i,
                    "team": int(r["team"]) if pd.notna(r.get("team")) else 0,
                    "status": str(r.get("status") or "a"),
                    "minutes": int(r["minutes"]) if pd.notna(r.get("minutes")) else 0,
                    "now_cost": int(r["now_cost"]) if pd.notna(r.get("now_cost")) else 0,
                }
                for i, r in players.iterrows()
            ],
        }
        save_snapshot(payload, day)
        written += 1
        logger.info(f"  FPL vaastav snapshot {day} ({label})")
    return written


def backfill_history(start_year: int = 2016, force: bool = False, max_new: int = 50) -> int:
    """
    Pull a few snapshots per season from 2016/17 (Sep/Nov/Jan/Mar).
    Returns the number of new files written.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    today = date.today()
    current = today.year if today.month >= 7 else today.year - 1
    written = 0
    months = (9, 11, 1, 3)
    for year in range(start_year, current + 1):
        for month in months:
            y = year + 1 if month <= 3 else year
            if date(y, month, 15) > today:
                continue
            day = date(y, month, 15)
            path = _snapshot_path(day)
            if path.exists() and not force:
                continue
            prefix = f"{y}{month:02d}"
            payload = _wayback_closest(prefix)
            time.sleep(0.4)
            if not payload or "elements" not in payload:
                continue
            save_snapshot(payload, day)
            written += 1
            logger.info(f"  FPL snapshot {day}")
            if written >= max_new:
                return written
    return written


def load_snapshots() -> list[tuple[pd.Timestamp, dict[str, dict[str, int]]]]:
    rows = []
    if not RAW_DIR.exists():
        return rows
    for path in sorted(RAW_DIR.glob("*.json")):
        try:
            day = pd.Timestamp(path.stem)
            with open(path, encoding="utf-8") as f:
                payload = json.load(f)
            rows.append((day.normalize(), injury_counts_from_bootstrap(payload)))
        except Exception:
            continue
    return rows


def attach_injury_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Join latest snapshot at or before each match date. Missing → 0."""
    out = df.copy()
    snaps = load_snapshots()
    if not snaps:
        out["home_inj_count"] = 0
        out["away_inj_count"] = 0
        out["home_key_out"] = 0
        out["away_key_out"] = 0
        return out

    snap_dates = [s[0] for s in snaps]
    snap_maps = [s[1] for s in snaps]

    def lookup(team: str, match_date) -> int:
        md = pd.Timestamp(match_date).normalize()
        chosen = None
        for d, m in zip(snap_dates, snap_maps):
            if d <= md:
                chosen = m
            else:
                break
        if not chosen:
            return 0
        return int(chosen.get(canonical_team_name(team), {}).get("inj", 0))

    def lookup_key(team: str, match_date) -> int:
        md = pd.Timestamp(match_date).normalize()
        chosen = None
        for d, m in zip(snap_dates, snap_maps):
            if d <= md:
                chosen = m
            else:
                break
        if not chosen:
            return 0
        return int(chosen.get(canonical_team_name(team), {}).get("key_out", 0))

    out["home_inj_count"] = [
        lookup(r["home_team"], r["date"]) for _, r in out.iterrows()
    ]
    out["away_inj_count"] = [
        lookup(r["away_team"], r["date"]) for _, r in out.iterrows()
    ]
    out["home_key_out"] = [
        lookup_key(r["home_team"], r["date"]) for _, r in out.iterrows()
    ]
    out["away_key_out"] = [
        lookup_key(r["away_team"], r["date"]) for _, r in out.iterrows()
    ]
    return out


def live_injury_counts() -> dict[str, dict[str, int]]:
    payload = fetch_live()
    if payload:
        save_snapshot(payload)
        return injury_counts_from_bootstrap(payload)
    snaps = load_snapshots()
    return snaps[-1][1] if snaps else {}
