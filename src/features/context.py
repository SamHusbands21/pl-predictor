"""
Match-context features: promotion, European hangover, all-competition rest,
and FPL first-teamer injury counts.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.features.pl_history import as_naive
from src.features.team_names import canonical_team_name

logger = logging.getLogger(__name__)

REST_CAP = 30
REST_DEFAULT = 7.0
EURO_DAYS_CAP = 14
EURO_HANGOVER_DAYS = 4
# pandas Monday=0; midweek UEFA is Tue/Wed/Thu
MIDWEEK_UEFA = {1, 2, 3}


def _norm_season(value: str) -> str:
    parts = str(value).split("/")
    if len(parts) != 2:
        return str(value)
    start = int(parts[0])
    end = parts[1]
    if len(end) == 2:
        return f"{start}/{start + 1}"
    return f"{start}/{int(end)}"


def promoted_by_season(fd_df: pd.DataFrame) -> dict[str, set[str]]:
    """Teams in season S that were not in S-1 (canonical names)."""
    hist = fd_df.copy()
    home_col = "HomeTeam" if "HomeTeam" in hist.columns else "home_team"
    away_col = "AwayTeam" if "AwayTeam" in hist.columns else "away_team"
    season_col = "season"
    hist["_s"] = hist[season_col].map(_norm_season)
    hist["_h"] = hist[home_col].map(canonical_team_name)
    hist["_a"] = hist[away_col].map(canonical_team_name)
    seasons = sorted(hist["_s"].dropna().unique())
    teams_by = {}
    for season in seasons:
        sub = hist[hist["_s"] == season]
        teams_by[season] = set(sub["_h"]) | set(sub["_a"])

    promoted = {}
    prev = None
    for season in seasons:
        current = teams_by[season]
        promoted[season] = (current - prev) if prev else set()
        prev = current
    return promoted


def attach_promoted(df: pd.DataFrame, promo: dict[str, set[str]]) -> pd.DataFrame:
    out = df.copy()
    out["home_promoted"] = [
        1 if row["home_team"] in promo.get(_norm_season(row["season"]), set()) else 0
        for _, row in out.iterrows()
    ]
    out["away_promoted"] = [
        1 if row["away_team"] in promo.get(_norm_season(row["season"]), set()) else 0
        for _, row in out.iterrows()
    ]
    return out


def explode_matches(df: pd.DataFrame, competition: str) -> pd.DataFrame:
    """One row per (team, date, competition)."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["date", "team", "competition"])
    work = df.copy()
    date_col = "Date" if "Date" in work.columns else "date"
    home_col = "HomeTeam" if "HomeTeam" in work.columns else "home_team"
    away_col = "AwayTeam" if "AwayTeam" in work.columns else "away_team"
    work["_d"] = pd.to_datetime(work[date_col]).map(as_naive).dt.normalize()
    home = pd.DataFrame({
        "date": work["_d"],
        "team": work[home_col].map(canonical_team_name),
        "competition": competition,
    })
    away = pd.DataFrame({
        "date": work["_d"],
        "team": work[away_col].map(canonical_team_name),
        "competition": competition,
    })
    long = pd.concat([home, away], ignore_index=True)
    long = long.dropna(subset=["date", "team"])
    return long


def build_match_calendar(
    pl_df: pd.DataFrame,
    europe_df: pd.DataFrame | None = None,
    cups_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    parts = [explode_matches(pl_df, "PL")]
    if europe_df is not None and not europe_df.empty:
        if "competition" in europe_df.columns:
            for code, sub in europe_df.groupby("competition"):
                parts.append(explode_matches(sub, str(code)))
        else:
            parts.append(explode_matches(europe_df, "UCL"))
    if cups_df is not None and not cups_df.empty:
        if "competition" in cups_df.columns:
            for code, sub in cups_df.groupby("competition"):
                parts.append(explode_matches(sub, str(code)))
        else:
            parts.append(explode_matches(cups_df, "CUP"))
    cal = pd.concat(parts, ignore_index=True)
    cal = cal.drop_duplicates(subset=["date", "team", "competition"])
    return cal.sort_values(["team", "date"]).reset_index(drop=True)


def _attach_days_before(
    df: pd.DataFrame,
    calendar: pd.DataFrame,
    team_col: str,
    out_col: str,
    cap: int,
    default: float,
) -> pd.Series:
    if calendar is None or calendar.empty:
        return pd.Series(default, index=df.index)

    left = pd.DataFrame({
        "team": df[team_col].map(canonical_team_name),
        "date": pd.to_datetime(df["date"]).map(as_naive).dt.normalize(),
        "_idx": df.index,
    }).sort_values("date")
    right = calendar[["team", "date"]].copy()
    right["date"] = pd.to_datetime(right["date"]).dt.normalize()
    right = right.sort_values("date").rename(columns={"date": "last_date"})

    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="last_date",
        by="team",
        direction="backward",
        allow_exact_matches=False,
    )
    days = (merged["date"] - merged["last_date"]).dt.days
    days = days.clip(upper=cap).fillna(default)
    return days.set_axis(merged["_idx"]).reindex(df.index).astype(float)


def _last_match_before(
    df: pd.DataFrame,
    calendar: pd.DataFrame,
    team_col: str,
    cap: int,
    default: float,
) -> tuple[pd.Series, pd.Series]:
    """Return (days_since, last_date) for each row."""
    empty_days = pd.Series(default, index=df.index, dtype=float)
    empty_dates = pd.Series(pd.NaT, index=df.index)
    if calendar is None or calendar.empty:
        return empty_days, empty_dates

    left = pd.DataFrame({
        "team": df[team_col].map(canonical_team_name),
        "date": pd.to_datetime(df["date"]).map(as_naive).dt.normalize(),
        "_idx": df.index,
    }).sort_values("date")
    right = calendar[["team", "date"]].copy()
    right["date"] = pd.to_datetime(right["date"]).dt.normalize()
    right = right.sort_values("date").rename(columns={"date": "last_date"})

    merged = pd.merge_asof(
        left,
        right,
        left_on="date",
        right_on="last_date",
        by="team",
        direction="backward",
        allow_exact_matches=False,
    )
    days = (merged["date"] - merged["last_date"]).dt.days
    days = days.clip(upper=cap).fillna(default)
    last = merged["last_date"]
    return (
        days.set_axis(merged["_idx"]).reindex(df.index).astype(float),
        last.set_axis(merged["_idx"]).reindex(df.index),
    )


def _midweek_hangover(days: pd.Series, last_dates: pd.Series) -> pd.Series:
    """1 iff last UEFA match was Tue–Thu and within EURO_HANGOVER_DAYS."""
    wd = pd.to_datetime(last_dates, errors="coerce").dt.dayofweek
    midweek = wd.isin(MIDWEEK_UEFA)
    recent = days.fillna(EURO_DAYS_CAP) <= EURO_HANGOVER_DAYS
    return (midweek & recent).fillna(False).astype(int)


def attach_rest(df: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["home_days_rest"] = _attach_days_before(
        out, calendar, "home_team", "home_days_rest", REST_CAP, REST_DEFAULT
    )
    out["away_days_rest"] = _attach_days_before(
        out, calendar, "away_team", "away_days_rest", REST_CAP, REST_DEFAULT
    )
    return out


def attach_euro(df: pd.DataFrame, europe_df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if europe_df is None or europe_df.empty:
        out["home_euro_days"] = float(EURO_DAYS_CAP)
        out["away_euro_days"] = float(EURO_DAYS_CAP)
        out["home_euro_hangover"] = 0
        out["away_euro_hangover"] = 0
        return out
    cal = explode_matches(europe_df, "UEFA")
    home_days, home_last = _last_match_before(
        out, cal, "home_team", EURO_DAYS_CAP, float(EURO_DAYS_CAP)
    )
    away_days, away_last = _last_match_before(
        out, cal, "away_team", EURO_DAYS_CAP, float(EURO_DAYS_CAP)
    )
    out["home_euro_days"] = home_days
    out["away_euro_days"] = away_days
    out["home_euro_hangover"] = _midweek_hangover(home_days, home_last)
    out["away_euro_hangover"] = _midweek_hangover(away_days, away_last)
    return out


def days_rest_live(calendar: pd.DataFrame, team: str, before) -> float:
    if calendar is None or calendar.empty:
        return REST_DEFAULT
    before_d = as_naive(before).normalize()
    team = canonical_team_name(team)
    prev = calendar[(calendar["team"] == team) & (calendar["date"] < before_d)]
    if prev.empty:
        return REST_DEFAULT
    last = as_naive(prev["date"].max()).normalize()
    return min(float((before_d - last).days), float(REST_CAP))


def load_context_tables(force_current: bool = True) -> dict:
    """Load UEFA, cups, promotion map, and refresh FPL live snapshot."""
    from src.collect.cups import download_all as download_cups, europe_from_cache
    from src.collect.football_data import ensure_season, load_cached
    from src.collect.fpl import live_injury_counts

    try:
        cups = download_cups(force=False)
        europe = europe_from_cache(cups)
        logger.info(f"  Cup/UEFA calendar: {len(cups)} ties ({len(europe)} UEFA)")
    except Exception as exc:
        logger.warning(f"Cup/UEFA calendar failed ({exc})")
        cups = pd.DataFrame()
        europe = pd.DataFrame()
    try:
        fd = load_cached()
        try:
            extra = ensure_season(2013)
            fd = pd.concat([extra, fd], ignore_index=True)
        except Exception as exc:
            logger.warning(f"2013/14 download failed ({exc}); 2014/15 promoted flags may be empty")
        promo = promoted_by_season(fd)
    except Exception as exc:
        logger.warning(f"Promotion table failed ({exc})")
        promo = {}
    try:
        from src.collect.fpl import backfill_vaastav, load_snapshots
        if len(load_snapshots()) < 8:
            logger.info("  Backfilling FPL injury snapshots (vaastav end-of-season)...")
            backfill_vaastav()
        inj = live_injury_counts()
    except Exception as exc:
        logger.warning(f"FPL snapshot failed ({exc})")
        inj = {}
    return {"europe": europe, "cups": cups, "promo": promo, "injuries": inj}


def euro_days_live(europe_df: pd.DataFrame, team: str, before) -> float:
    days, _ = _euro_live_pair(europe_df, team, before)
    return days


def euro_hangover_live(europe_df: pd.DataFrame, team: str, before) -> int:
    days, last = _euro_live_pair(europe_df, team, before)
    flags = _midweek_hangover(pd.Series([days]), pd.Series([last]))
    return int(flags.iloc[0])


def _euro_live_pair(europe_df: pd.DataFrame, team: str, before) -> tuple[float, pd.Timestamp]:
    if europe_df is None or europe_df.empty:
        return float(EURO_DAYS_CAP), pd.NaT
    cal = explode_matches(europe_df, "UEFA")
    dummy = pd.DataFrame({
        "home_team": [canonical_team_name(team)],
        "date": [as_naive(before).normalize()],
    })
    dummy.index = [0]
    days, last = _last_match_before(
        dummy, cal, "home_team", EURO_DAYS_CAP, float(EURO_DAYS_CAP)
    )
    return float(days.iloc[0]), last.iloc[0]
