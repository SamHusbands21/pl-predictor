"""
Repair Premier League history by stitching completed Understat results
into football-data whenever a (date, home, away) key is missing.

Used by both engineer.py (train) and live.py so form / Elo see the same table.
Does not apply a global date cutoff — holes in an older season stay fillable
after a newer season file has already started.
"""

from __future__ import annotations

import logging

import pandas as pd

from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)


def as_naive(value) -> pd.Timestamp:
    ts = pd.to_datetime(value)
    if getattr(ts, "tz", None) is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _season_from_date(ts: pd.Timestamp) -> str:
    year = int(ts.year if ts.month >= 7 else ts.year - 1)
    return f"{year}/{year + 1}"


def stitch_understat_pl(hist_df: pd.DataFrame, xg_df: pd.DataFrame) -> pd.DataFrame:
    """
    Append completed Understat PL matches that are not already in football-data.

    hist_df uses HomeTeam / AwayTeam / Date (football-data convention).
    """
    if xg_df is None or xg_df.empty:
        return hist_df
    if "goals_home" not in xg_df.columns or "goals_away" not in xg_df.columns:
        return hist_df

    hist = hist_df.copy()
    hist["Date"] = hist["Date"].map(as_naive).map(lambda ts: ts.normalize())
    hist["HomeTeam"] = hist["HomeTeam"].map(canonical_team_name)
    hist["AwayTeam"] = hist["AwayTeam"].map(canonical_team_name)
    existing = set(zip(hist["Date"], hist["HomeTeam"], hist["AwayTeam"]))

    extra_rows = []
    for _, row in xg_df.iterrows():
        match_date = as_naive(row["date"]).normalize()
        home = canonical_team_name(row.get("home_team"))
        away = canonical_team_name(row.get("away_team"))
        if not home or not away:
            continue
        if (match_date, home, away) in existing:
            continue
        goals_home, goals_away = row.get("goals_home"), row.get("goals_away")
        if pd.isna(goals_home) or pd.isna(goals_away):
            continue
        goals_home, goals_away = int(goals_home), int(goals_away)
        result = "H" if goals_home > goals_away else ("A" if goals_away > goals_home else "D")
        extra_rows.append({
            "Date": match_date,
            "HomeTeam": home,
            "AwayTeam": away,
            "FTHG": goals_home,
            "FTAG": goals_away,
            "FTR": result,
            "season": row.get("season") or _season_from_date(match_date),
        })

    if not extra_rows:
        return hist

    extra = pd.DataFrame(extra_rows)
    logger.info(f"  Appended {len(extra)} Understat PL results missing from football-data.")
    combined = pd.concat([hist, extra], ignore_index=True)
    return combined.sort_values("Date").reset_index(drop=True)
