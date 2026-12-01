"""
Full feature engineering pipeline.

Takes the merged football-data + understat xG DataFrame, computes Elo / xG-Elo
ratings, then builds all match-level features. All features are strictly
pre-match (no leakage).

Outputs a parquet file at data/processed/features.parquet with columns:

  --- identifiers ---
  date, home_team, away_team, season

  --- Elo ---
  elo_home, elo_away, elo_diff
  xg_elo_home, xg_elo_away, xg_elo_diff

  --- form (rolling, team-level) ---
  home_ppg_5, home_ppg_10       # points per game last 5/10 matches
  away_ppg_5, away_ppg_10
  home_xgf_5, home_xga_5        # rolling xG for/against last 5 matches
  away_xgf_5, away_xga_5
  home_xgf_10, home_xga_10      # rolling xG for/against last 10 (trees + Poisson)
  away_xgf_10, away_xga_10
  home_gf_5, home_ga_5          # rolling goals for/against last 5
  away_gf_5, away_ga_5

  --- rest ---
  home_days_rest, away_days_rest

  --- head-to-head ---
  h2h_home_win_rate             # home team win rate in last 5 H2H meetings

  --- target ---
  target                        # 0=Home win, 1=Draw, 2=Away win

  --- scorelines (Dixon–Coles fit only, NOT fed to trees) ---
  fthg, ftag

  --- odds (kept for evaluation only, NOT fed to model) ---
  odds_home, odds_draw, odds_away
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.elo import EloSystem
from src.features.xg_elo import XgEloSystem

logger = logging.getLogger(__name__)

PROCESSED_DIR = Path(__file__).parents[2] / "data" / "processed"


XG_KEYS = ["date", "home_team", "away_team"]
XG_ROLL_COLS = ["xgf_5", "xga_5", "xgf_10", "xga_10"]
DEFAULT_LEAGUE_XG = 1.35


def merge_xg(
    matches: pd.DataFrame,
    us_df: pd.DataFrame,
    extra_xg: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Attach xg_home / xg_away / xg_source to matches (date, home_team, away_team).

    Understat first, then ``extra_xg`` (FotMob gap-fill). Dates may differ by a
    day between sources (UTC kickoff vs UK date). Unmatched matches keep NaN —
    never 0, which would read as a goalless non-performance downstream.
    """
    m = matches.drop(
        columns=[c for c in ("xg_home", "xg_away", "xg_source") if c in matches.columns]
    ).copy()
    m["date"] = pd.to_datetime(m["date"]).dt.normalize()
    m["xg_home"] = np.nan
    m["xg_away"] = np.nan
    m["xg_source"] = None

    sources = [(us_df, "understat")]
    if extra_xg is not None and not extra_xg.empty:
        sources.append((extra_xg, "fotmob"))

    for src, name in sources:
        if src is None or src.empty:
            continue
        x = src[XG_KEYS + ["xg_home", "xg_away"]].copy()
        x["date"] = pd.to_datetime(x["date"]).dt.normalize()
        x = x.dropna(subset=["xg_home", "xg_away"]).drop_duplicates(XG_KEYS)
        for offset in (0, -1, 1):
            need = m["xg_home"].isna()
            if not need.any():
                break
            shifted = x.assign(date=x["date"] + pd.Timedelta(days=offset))
            hit = (
                m.loc[need, XG_KEYS].reset_index()
                .merge(shifted, on=XG_KEYS, how="inner")
                .drop_duplicates("index")
                .set_index("index")
            )
            if hit.empty:
                continue
            m.loc[hit.index, "xg_home"] = hit["xg_home"]
            m.loc[hit.index, "xg_away"] = hit["xg_away"]
            m.loc[hit.index, "xg_source"] = name
    return m


LEAGUE_MU_WINDOW = 380


def league_xg_mu(df: pd.DataFrame) -> pd.Series:
    """
    Pre-match league xG per team-match: mean over the previous LEAGUE_MU_WINDOW
    matches (a season). Tracks the post-2022 rise in xG that a frozen mean misses.
    """
    order = pd.to_datetime(df["date"]).sort_values(kind="stable").index
    per_match = ((df["xg_home"] + df["xg_away"]) / 2.0).loc[order]
    mu = per_match.shift(1).rolling(LEAGUE_MU_WINDOW, min_periods=50).mean()
    return mu.fillna(DEFAULT_LEAGUE_XG).reindex(df.index)


def current_league_xg_mu(df: pd.DataFrame) -> float:
    """League xG per team-match over the most recent LEAGUE_MU_WINDOW matches."""
    recent = df.sort_values("date").tail(LEAGUE_MU_WINDOW)
    v = float(((recent["xg_home"] + recent["xg_away"]) / 2.0).mean())
    return v if np.isfinite(v) and v > 0 else DEFAULT_LEAGUE_XG


def fotmob_gap_xg(matches: pd.DataFrame, us_df: pd.DataFrame) -> pd.DataFrame | None:
    """FotMob xG for recent played matches Understat lacks (best-effort)."""
    from src.collect.fotmob_xg import gap_fill_xg

    dates = pd.to_datetime(matches["date"]).dt.normalize()
    recent = matches.loc[dates >= dates.max() - pd.Timedelta(days=300), XG_KEYS].copy()
    recent["date"] = pd.to_datetime(recent["date"]).dt.normalize()
    try:
        return gap_fill_xg(recent, us_df)
    except Exception as exc:
        logger.warning(f"FotMob xG gap-fill failed ({exc}); missing xG stays NaN.")
        return None


def _merge_xg(
    fd_df: pd.DataFrame,
    us_df: pd.DataFrame,
    extra_xg: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Left-join xG onto football-data matches (HomeTeam / AwayTeam / Date)."""
    fd = fd_df.rename(columns={
        "HomeTeam": "home_team",
        "AwayTeam": "away_team",
        "Date": "date",
    })
    merged = merge_xg(fd, us_df, extra_xg)
    return merged.sort_values("date").reset_index(drop=True)


def _encode_target(ftr_series: pd.Series) -> pd.Series:
    """H → 0, D → 1, A → 2"""
    return ftr_series.map({"H": 0, "D": 1, "A": 2})


def _best_odds(row: pd.Series) -> tuple[float | None, float | None, float | None]:
    """Pick best available odds: Betfair Exchange first, then Bet365 fallback."""
    def pick(bf, b365):
        return bf if pd.notna(bf) and bf > 1.0 else (b365 if pd.notna(b365) and b365 > 1.0 else None)
    return (
        pick(row.get("BFEH"), row.get("B365H")),
        pick(row.get("BFED"), row.get("B365D")),
        pick(row.get("BFEA"), row.get("B365A")),
    )


def _rolling_team_stats(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute rolling per-team features using only past matches (shift by 1).
    Adds columns for home and away teams separately.
    """
    df = df.copy().sort_values("date").reset_index(drop=True)

    # Build a long-form table: one row per team per match
    home_rows = df[["date", "home_team", "FTR", "xg_home", "xg_away",
                    "FTHG", "FTAG"]].copy()
    home_rows.columns = ["date", "team", "result", "xgf", "xga", "gf", "ga"]
    home_rows["points"] = home_rows["result"].map({"H": 3.0, "D": 1.0, "A": 0.0})
    home_rows["is_home"] = True

    away_rows = df[["date", "away_team", "FTR", "xg_away", "xg_home",
                    "FTAG", "FTHG"]].copy()
    away_rows.columns = ["date", "team", "result", "xgf", "xga", "gf", "ga"]
    away_rows["points"] = away_rows["result"].map({"H": 0.0, "D": 1.0, "A": 3.0})
    away_rows["is_home"] = False

    long = pd.concat([home_rows, away_rows], ignore_index=True)
    long = long.sort_values(["team", "date"]).reset_index(drop=True)

    def rolling_shifted(series: pd.Series, window: int) -> pd.Series:
        """Shift by 1 before rolling so we never include the current match."""
        return series.shift(1).rolling(window, min_periods=1).mean()

    team_stats = {}
    for team, grp in long.groupby("team"):
        grp = grp.sort_values("date")
        team_stats[team] = pd.DataFrame({
            "date": grp["date"].values,
            "ppg_5": rolling_shifted(grp["points"], 5).values,
            "ppg_10": rolling_shifted(grp["points"], 10).values,
            "xgf_5": rolling_shifted(grp["xgf"], 5).values,
            "xga_5": rolling_shifted(grp["xga"], 5).values,
            "xgf_10": rolling_shifted(grp["xgf"], 10).values,
            "xga_10": rolling_shifted(grp["xga"], 10).values,
            "gf_5": rolling_shifted(grp["gf"], 5).values,
            "ga_5": rolling_shifted(grp["ga"], 5).values,
            "last_date": grp["date"].shift(1).values,
        })

    # Map back to home/away
    def get_stat(team: str, date: pd.Timestamp, col: str) -> float:
        ts = team_stats.get(team)
        if ts is None:
            return np.nan
        row = ts[ts["date"] == date]
        return float(row[col].iloc[0]) if len(row) > 0 else np.nan

    def get_last_date(team: str, date: pd.Timestamp):
        ts = team_stats.get(team)
        if ts is None:
            return pd.NaT
        row = ts[ts["date"] == date]
        if len(row) == 0:
            return pd.NaT
        val = row["last_date"].iloc[0]
        return pd.NaT if pd.isna(val) else val

    stat_cols = ["ppg_5", "ppg_10", "xgf_5", "xga_5", "xgf_10", "xga_10", "gf_5", "ga_5"]
    for prefix, team_col in [("home", "home_team"), ("away", "away_team")]:
        for col in stat_cols:
            df[f"{prefix}_{col}"] = [
                get_stat(row[team_col], row["date"], col)
                for _, row in df.iterrows()
            ]
        df[f"{prefix}_last_date"] = [
            get_last_date(row[team_col], row["date"])
            for _, row in df.iterrows()
        ]

    if "league_xg_mu" in df.columns:
        league_xg = df["league_xg_mu"]
    else:
        league_xg = float(pd.to_numeric(long["xgf"], errors="coerce").mean())
        if not np.isfinite(league_xg):
            league_xg = DEFAULT_LEAGUE_XG
    for prefix in ("home", "away"):
        for col in XG_ROLL_COLS:
            df[f"{prefix}_{col}"] = df[f"{prefix}_{col}"].fillna(league_xg)

    df["home_days_rest"] = (
        df["date"] - pd.to_datetime(df["home_last_date"])
    ).dt.days.clip(upper=30)
    df["away_days_rest"] = (
        df["date"] - pd.to_datetime(df["away_last_date"])
    ).dt.days.clip(upper=30)

    df = df.drop(columns=["home_last_date", "away_last_date"])
    return df


def _h2h_win_rate(df: pd.DataFrame, n: int = 5) -> pd.Series:
    """
    Home team's win rate in the last `n` head-to-head meetings (strictly
    before the current match).
    """
    df = df.copy().sort_values("date").reset_index(drop=True)
    win_rates = []

    for i, row in df.iterrows():
        home, away, date = row["home_team"], row["away_team"], row["date"]
        # Matches between these two teams (in either direction) before this match
        mask = (
            (df.index < i)
            & (
                ((df["home_team"] == home) & (df["away_team"] == away))
                | ((df["home_team"] == away) & (df["away_team"] == home))
            )
        )
        past = df[mask].tail(n)
        if len(past) == 0:
            win_rates.append(0.5)  # no history → neutral
            continue

        wins = 0
        for _, m in past.iterrows():
            if m["home_team"] == home:
                wins += 1 if m["FTR"] == "H" else (0.5 if m["FTR"] == "D" else 0)
            else:
                wins += 1 if m["FTR"] == "A" else (0.5 if m["FTR"] == "D" else 0)
        win_rates.append(wins / len(past))

    return pd.Series(win_rates, index=df.index)


def build_features(
    fd_df: pd.DataFrame,
    us_df: pd.DataFrame,
    save: bool = True,
) -> pd.DataFrame:
    """
    Main entry point. Merges data sources, computes all features, returns
    a clean feature DataFrame.
    """
    from src.features.context import (
        attach_euro,
        attach_promoted,
        attach_rest,
        build_match_calendar,
        load_context_tables,
    )
    from src.features.pl_history import stitch_understat_pl

    logger.info("Stitching missing Understat PL results into football-data...")
    fd_df = stitch_understat_pl(fd_df, us_df)

    logger.info("Merging football-data and understat xG (FotMob gap-fill)...")
    keys = fd_df.rename(columns={"HomeTeam": "home_team", "AwayTeam": "away_team", "Date": "date"})
    df = _merge_xg(fd_df, us_df, fotmob_gap_xg(keys, us_df))
    n_missing = int(df["xg_home"].isna().sum())
    logger.info(f"  xG coverage: {len(df) - n_missing}/{len(df)} matches ({n_missing} missing)")
    df["league_xg_mu"] = league_xg_mu(df)

    logger.info("Computing Elo ratings...")
    elo = EloSystem(k=20, home_advantage=75)
    df = elo.fit_transform(df.rename(columns={
        "home_team": "HomeTeam", "away_team": "AwayTeam", "date": "Date"
    }))
    df = df.rename(columns={"HomeTeam": "home_team", "AwayTeam": "away_team", "Date": "date"})

    logger.info("Computing xG-Elo ratings...")
    xg_elo = XgEloSystem(k=20, home_advantage=75)
    df = xg_elo.fit_transform(df)

    logger.info("Computing rolling team stats...")
    df = _rolling_team_stats(df)

    logger.info("Computing H2H win rates...")
    df["h2h_home_win_rate"] = _h2h_win_rate(df)

    logger.info("Attaching promotion, rest calendar, Europe, and FPL injuries...")
    ctx = load_context_tables(force_current=False)
    calendar = build_match_calendar(df, ctx["europe"], ctx["cups"])
    df = attach_rest(df, calendar)
    df = attach_promoted(df, ctx["promo"])
    df = attach_euro(df, ctx["europe"])
    from src.collect.fpl import attach_injury_counts
    df = attach_injury_counts(df)

    # Odds
    df[["odds_home", "odds_draw", "odds_away"]] = df.apply(
        lambda r: pd.Series(_best_odds(r)), axis=1
    )

    df["target"] = _encode_target(df["FTR"])
    df["fthg"] = pd.to_numeric(df.get("FTHG"), errors="coerce")
    df["ftag"] = pd.to_numeric(df.get("FTAG"), errors="coerce")

    # Final feature set
    feature_cols = [
        "date", "home_team", "away_team", "season",
        "elo_home", "elo_away", "elo_diff",
        "xg_elo_home", "xg_elo_away", "xg_elo_diff",
        "home_ppg_5", "home_ppg_10",
        "away_ppg_5", "away_ppg_10",
        "home_xgf_5", "home_xga_5",
        "away_xgf_5", "away_xga_5",
        "home_xgf_10", "home_xga_10",
        "away_xgf_10", "away_xga_10",
        "xg_home", "xg_away", "league_xg_mu",
        "home_gf_5", "home_ga_5",
        "away_gf_5", "away_ga_5",
        "home_days_rest", "away_days_rest",
        "h2h_home_win_rate",
        "home_promoted", "away_promoted",
        "home_euro_hangover", "away_euro_hangover",
        "home_euro_days", "away_euro_days",
        "home_inj_count", "away_inj_count",
        "home_key_out", "away_key_out",
        "target",
        "fthg", "ftag",
        "odds_home", "odds_draw", "odds_away",
    ]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        logger.warning(f"Missing columns (will be filled with NaN): {missing}")
        for c in missing:
            df[c] = np.nan

    out = df[feature_cols].copy()
    out = out.dropna(subset=["target"])

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        path = PROCESSED_DIR / "features.parquet"
        out.to_parquet(path, index=False)
        logger.info(f"Saved features to {path} ({len(out)} rows)")

    return out


MODEL_FEATURES = [
    "elo_home", "elo_away", "elo_diff",
    "xg_elo_home", "xg_elo_away", "xg_elo_diff",
    "home_ppg_5", "home_ppg_10",
    "away_ppg_5", "away_ppg_10",
    "home_xgf_5", "home_xga_5",
    "away_xgf_5", "away_xga_5",
    "home_xgf_10", "home_xga_10",
    "away_xgf_10", "away_xga_10",
    "home_gf_5", "home_ga_5",
    "away_gf_5", "away_ga_5",
    "home_days_rest", "away_days_rest",
    "h2h_home_win_rate",
    "home_promoted", "away_promoted",
    "home_euro_hangover", "away_euro_hangover",
    "home_euro_days", "away_euro_days",
    "home_inj_count", "away_inj_count",
    "home_key_out", "away_key_out",
]


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    from src.collect.football_data import load_cached as load_fd
    from src.collect.understat import download_all as download_us

    try:
        fd_df = load_fd()
        us_df = download_us()
    except Exception as e:
        print(f"Error: {e}")
        print("Run src/collect/football_data.py first; set SCRAPERAPI_KEY for understat on CI.")
        sys.exit(1)

    features = build_features(fd_df, us_df)
    print(features.head())
    print(f"\nShape: {features.shape}")
    print(f"\nTarget distribution:\n{features['target'].value_counts()}")
