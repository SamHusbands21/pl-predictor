"""
Daily live pipeline entrypoint.

Steps:
  1. Download latest historical results from football-data.co.uk
  2. Download/refresh understat xG data (current season always re-fetched via ScraperAPI)
  3. Rebuild ELO / xG-ELO ratings up to today
  4. Load trained models
  5. Fetch upcoming EPL fixtures + current odds from Betfair Exchange
  6. Generate predictions and identify value bets
  7. Write output/recommendations.json

This script is called by GitHub Actions daily at 08:00 UTC.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Ensure project root is on path when run as a script
ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from src.collect.betfair import get_upcoming_epl_fixtures, get_upcoming_fixtures_fotmob
from src.collect.football_data import download_all as download_fd
from src.collect.understat import download_all as download_us
from src.features.display_names import FEATURE_DISPLAY_NAMES
from src.features.elo import EloSystem
from src.features.xg_elo import XgEloSystem
from src.collect import understat as understat_mod
from src.features.engineer import (
    DEFAULT_LEAGUE_XG,
    LEAGUE_MU_WINDOW,
    MODEL_FEATURES,
    XG_ROLL_COLS,
    current_league_xg_mu,
    fotmob_gap_xg,
    merge_xg,
)
from src.features.team_names import canonical_team_name
from src.models.config import load_strategy
from src.collect.fotmob_squad import attach_squads
from src.features.context import (
    build_match_calendar,
    days_rest_live,
    euro_days_live,
    euro_hangover_live,
    load_context_tables,
)
from src.features.pl_history import stitch_understat_pl
from src.models.poisson_xg import LAMBDA_FLOOR, fixture_payload, guarded_inputs
from src.models.train import load_models, _ensemble_proba
from src.models.value_bets import assign_weekly_picks

logger = logging.getLogger(__name__)

OUTPUT_DIR = ROOT / "output"

OUTCOME_NAMES = ["home", "draw", "away"]
SHAP_TOP_N = 10
SCHEMA_VERSION = 5
# Fixtures where either team lacks xG for this many of its last 5 matches
# are kept off the weekly picks.
XG_STALE_MISSING = 2


def _get_current_elo_ratings(
    hist_df: pd.DataFrame,
    hist_xg: pd.DataFrame,
) -> tuple[dict[str, float], dict[str, float]]:
    """Fit Elo on results and xG-Elo on the xG-merged history; return current ratings."""
    elo = EloSystem(k=20, home_advantage=75)
    elo.fit_transform(hist_df)

    xg_elo = XgEloSystem(k=20, home_advantage=75)
    xg_elo.fit_transform(hist_xg)

    return elo.get_current_ratings(), xg_elo.get_current_ratings()


def _prepare_hist_with_xg(
    hist_df: pd.DataFrame,
    xg_df: pd.DataFrame,
    extra_xg: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Return the historical match table renamed to the engineer.py convention
    (home_team / away_team / date) with xG attached (Understat, then FotMob
    gap-fill). Missing xG stays NaN.
    """
    hist = hist_df.rename(columns={
        "HomeTeam": "home_team", "AwayTeam": "away_team", "Date": "date"
    }).copy()
    hist = merge_xg(hist, xg_df, extra_xg)
    return hist.sort_values("date").reset_index(drop=True)


def _xg_health(hist: pd.DataFrame, understat_ok: bool | None) -> dict:
    """Current-season xG coverage of played matches."""
    dates = pd.to_datetime(hist["date"])
    latest = dates.max()
    season_start = pd.Timestamp(latest.year if latest.month >= 7 else latest.year - 1, 7, 1)
    cur = hist.loc[dates >= season_start]
    have = cur["xg_home"].notna()
    by_source = cur["xg_source"].value_counts().to_dict() if "xg_source" in cur else {}
    return {
        "xg_coverage": round(float(have.mean()), 4) if len(cur) else None,
        "xg_matches": int(have.sum()),
        "played_matches": int(len(cur)),
        "xg_last_date": (
            pd.Timestamp(cur.loc[have, "date"].max()).strftime("%Y-%m-%d") if have.any() else None
        ),
        "last_result_date": latest.strftime("%Y-%m-%d") if pd.notna(latest) else None,
        "xg_sources": {str(k): int(v) for k, v in by_source.items()},
        "understat_ok": understat_ok,
    }


def _current_team_form(hist: pd.DataFrame, team: str) -> dict[str, float]:
    """
    Rolling form going into the team's next match: means over its last 5 / 10
    matches at any venue (same definition as _rolling_team_stats, which uses
    the matches strictly before each fixture). Missing xG is skipped.
    """
    h = hist.loc[hist["home_team"] == team]
    a = hist.loc[hist["away_team"] == team]
    long = pd.concat([
        pd.DataFrame({
            "date": h["date"], "xgf": h["xg_home"], "xga": h["xg_away"],
            "gf": h["FTHG"], "ga": h["FTAG"],
            "points": h["FTR"].map({"H": 3.0, "D": 1.0, "A": 0.0}),
        }),
        pd.DataFrame({
            "date": a["date"], "xgf": a["xg_away"], "xga": a["xg_home"],
            "gf": a["FTAG"], "ga": a["FTHG"],
            "points": a["FTR"].map({"H": 0.0, "D": 1.0, "A": 3.0}),
        }),
    ]).dropna(subset=["points"]).sort_values("date")
    for c in ("xgf", "xga", "gf", "ga"):
        long[c] = pd.to_numeric(long[c], errors="coerce")
    l5, l10 = long.tail(5), long.tail(10)
    return {
        "ppg_5": l5["points"].mean(), "ppg_10": l10["points"].mean(),
        "xgf_5": l5["xgf"].mean(), "xga_5": l5["xga"].mean(),
        "xgf_10": l10["xgf"].mean(), "xga_10": l10["xga"].mean(),
        "gf_5": l5["gf"].mean(), "ga_5": l5["ga"].mean(),
    }


def _team_recent_xg_missing(hist: pd.DataFrame, team: str, n: int = 5) -> int:
    """How many of the team's last n matches have no xG."""
    rows = hist.loc[(hist["home_team"] == team) | (hist["away_team"] == team)].tail(n)
    return int(rows["xg_home"].isna().sum())


def _as_naive(value) -> pd.Timestamp:
    """Parse a datetime and drop timezone so rest-day diffs stay numeric."""
    ts = pd.to_datetime(value)
    if getattr(ts, "tz", None) is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _append_understat_results(hist_df: pd.DataFrame, xg_df: pd.DataFrame) -> pd.DataFrame:
    """Fill any missing PL results from Understat (no global date cutoff)."""
    return stitch_understat_pl(hist_df, xg_df)


def _last_n_matches(hist: pd.DataFrame, team: str, n: int = 5) -> list[dict]:
    """
    Return the most recent n matches for a team (newest first) with result,
    opponent, venue, and score. Taken from both home and away appearances.
    """
    home_rows = hist.loc[
        hist["home_team"] == team, ["date", "away_team", "FTR", "FTHG", "FTAG"]
    ].copy()
    home_rows["result"] = home_rows["FTR"].map({"H": "W", "D": "D", "A": "L"})
    home_rows["opponent"] = home_rows["away_team"]
    home_rows["venue"] = "home"
    home_rows["goals_for"] = home_rows["FTHG"]
    home_rows["goals_against"] = home_rows["FTAG"]

    away_rows = hist.loc[
        hist["away_team"] == team, ["date", "home_team", "FTR", "FTHG", "FTAG"]
    ].copy()
    away_rows["result"] = away_rows["FTR"].map({"H": "L", "D": "D", "A": "W"})
    away_rows["opponent"] = away_rows["home_team"]
    away_rows["venue"] = "away"
    away_rows["goals_for"] = away_rows["FTAG"]
    away_rows["goals_against"] = away_rows["FTHG"]

    cols = ["date", "result", "opponent", "venue", "goals_for", "goals_against"]
    combined = pd.concat([home_rows[cols], away_rows[cols]], ignore_index=True)
    combined = combined.dropna(subset=["result"]).sort_values("date", ascending=False).head(n)

    matches = []
    for _, row in combined.iterrows():
        goals_for = None if pd.isna(row["goals_for"]) else int(row["goals_for"])
        goals_against = None if pd.isna(row["goals_against"]) else int(row["goals_against"])
        matches.append({
            "result": row["result"],
            "date": _as_naive(row["date"]).strftime("%Y-%m-%d"),
            "opponent": row["opponent"],
            "venue": row["venue"],
            "goals_for": goals_for,
            "goals_against": goals_against,
        })
    return matches


def _build_fixture_features(
    fixture: dict,
    elo_ratings: dict[str, float],
    xg_elo_ratings: dict[str, float],
    hist: pd.DataFrame,
    hist_with_stats: pd.DataFrame,
    calendar: pd.DataFrame | None = None,
    europe_df: pd.DataFrame | None = None,
    promo: dict | None = None,
    injuries: dict | None = None,
    league_xg: float = DEFAULT_LEAGUE_XG,
) -> dict[str, float]:
    """
    Build model features for a single upcoming fixture.
    Rolling stats use strictly historical data (no future leakage).
    """
    home, away = fixture["home"], fixture["away"]
    default_elo = 1500.0

    elo_home = elo_ratings.get(home, default_elo)
    elo_away = elo_ratings.get(away, default_elo)
    xg_elo_home = xg_elo_ratings.get(home, default_elo)
    xg_elo_away = xg_elo_ratings.get(away, default_elo)

    form = {home: _current_team_form(hist, home), away: _current_team_form(hist, away)}

    def last_stat(team_col: str, team: str, stat: str) -> float:
        col = stat.split("_", 1)[1]
        val = form[team].get(col, np.nan)
        if pd.isna(val):
            return league_xg if col in XG_ROLL_COLS else 0.0
        return float(val)

    def days_rest(team: str) -> float:
        if calendar is not None and not getattr(calendar, "empty", True):
            return days_rest_live(calendar, team, fixture["date"])
        mask = (
            (hist_with_stats["home_team"] == team)
            | (hist_with_stats["away_team"] == team)
        )
        rows = hist_with_stats.loc[mask]
        if rows.empty:
            return 7.0
        last_date = _as_naive(rows["date"].max())
        fix_date = _as_naive(fixture["date"])
        return min(float((fix_date.normalize() - last_date.normalize()).days), 30.0)

    season_start = _as_naive(fixture["date"])
    season_key = (
        f"{season_start.year}/{season_start.year + 1}"
        if season_start.month >= 7
        else f"{season_start.year - 1}/{season_start.year}"
    )
    promo = promo or {}
    inj = injuries or {}
    home_euro = euro_days_live(europe_df, home, fixture["date"]) if europe_df is not None else 14.0
    away_euro = euro_days_live(europe_df, away, fixture["date"]) if europe_df is not None else 14.0

    # H2H win rate from recent meetings (in historical data only)
    h2h_mask = (
        ((hist["home_team"] == home) & (hist["away_team"] == away))
        | ((hist["home_team"] == away) & (hist["away_team"] == home))
    )
    h2h_matches = hist[h2h_mask].tail(5)
    if len(h2h_matches) == 0:
        h2h_rate = 0.5
    else:
        wins = 0.0
        for _, m in h2h_matches.iterrows():
            if m["home_team"] == home:
                wins += 1 if m["FTR"] == "H" else (0.5 if m["FTR"] == "D" else 0)
            else:
                wins += 1 if m["FTR"] == "A" else (0.5 if m["FTR"] == "D" else 0)
        h2h_rate = wins / len(h2h_matches)

    return {
        "elo_home": elo_home,
        "elo_away": elo_away,
        "elo_diff": elo_home - elo_away,
        "xg_elo_home": xg_elo_home,
        "xg_elo_away": xg_elo_away,
        "xg_elo_diff": xg_elo_home - xg_elo_away,
        "home_ppg_5": last_stat("home_team", home, "home_ppg_5"),
        "home_ppg_10": last_stat("home_team", home, "home_ppg_10"),
        "away_ppg_5": last_stat("away_team", away, "away_ppg_5"),
        "away_ppg_10": last_stat("away_team", away, "away_ppg_10"),
        "home_xgf_5": last_stat("home_team", home, "home_xgf_5"),
        "home_xga_5": last_stat("home_team", home, "home_xga_5"),
        "away_xgf_5": last_stat("away_team", away, "away_xgf_5"),
        "away_xga_5": last_stat("away_team", away, "away_xga_5"),
        "home_xgf_10": last_stat("home_team", home, "home_xgf_10"),
        "home_xga_10": last_stat("home_team", home, "home_xga_10"),
        "away_xgf_10": last_stat("away_team", away, "away_xgf_10"),
        "away_xga_10": last_stat("away_team", away, "away_xga_10"),
        "home_gf_5": last_stat("home_team", home, "home_gf_5"),
        "home_ga_5": last_stat("home_team", home, "home_ga_5"),
        "away_gf_5": last_stat("away_team", away, "away_gf_5"),
        "away_ga_5": last_stat("away_team", away, "away_ga_5"),
        "home_days_rest": days_rest(home),
        "away_days_rest": days_rest(away),
        "h2h_home_win_rate": h2h_rate,
        "home_promoted": 1 if home in promo.get(season_key, set()) else 0,
        "away_promoted": 1 if away in promo.get(season_key, set()) else 0,
        "home_euro_days": home_euro,
        "away_euro_days": away_euro,
        "home_euro_hangover": (
            euro_hangover_live(europe_df, home, fixture["date"])
            if europe_df is not None else 0
        ),
        "away_euro_hangover": (
            euro_hangover_live(europe_df, away, fixture["date"])
            if europe_df is not None else 0
        ),
        "home_inj_count": int((inj.get(home) or {}).get("inj", 0)),
        "away_inj_count": int((inj.get(away) or {}).get("inj", 0)),
        "home_key_out": int((inj.get(home) or {}).get("key_out", 0)),
        "away_key_out": int((inj.get(away) or {}).get("key_out", 0)),
    }


def _build_fixture_context(
    home: str,
    away: str,
    features: dict[str, float],
    hist: pd.DataFrame,
) -> dict:
    """
    Assemble the human-readable explanation payload (form + match context) shown
    under an expanded fixture tile on the website.
    """
    def team_block(prefix: str, team: str) -> dict:
        matches = _last_n_matches(hist, team, 5)
        return {
            "elo":    round(float(features[f"elo_{prefix}"]), 1),
            "xg_elo": round(float(features[f"xg_elo_{prefix}"]), 1),
            "ppg_5":  round(float(features[f"{prefix}_ppg_5"]), 2),
            "ppg_10": round(float(features[f"{prefix}_ppg_10"]), 2),
            "xgf_5":  round(float(features[f"{prefix}_xgf_5"]), 2),
            "xga_5":  round(float(features[f"{prefix}_xga_5"]), 2),
            "gf_5":   round(float(features[f"{prefix}_gf_5"]), 2),
            "ga_5":   round(float(features[f"{prefix}_ga_5"]), 2),
            "last5":  [m["result"] for m in matches],
            "recent_matches": matches,
        }

    return {
        "form": {
            "home": team_block("home", home),
            "away": team_block("away", away),
        },
        "match_context": {
            "rest_days": {
                "home": int(round(float(features["home_days_rest"]))),
                "away": int(round(float(features["away_days_rest"]))),
            },
            "h2h_home_winrate": round(float(features["h2h_home_win_rate"]), 3),
            "promoted": {
                "home": int(features.get("home_promoted") or 0),
                "away": int(features.get("away_promoted") or 0),
            },
            "euro_hangover": {
                "home": int(features.get("home_euro_hangover") or 0),
                "away": int(features.get("away_euro_hangover") or 0),
            },
            "key_out": {
                "home": int(features.get("home_key_out") or 0),
                "away": int(features.get("away_key_out") or 0),
            },
        },
    }


def _per_class_shap(explainer, X_row: np.ndarray, cls: int) -> tuple[np.ndarray, float]:
    """
    Return (shap_vector_for_class, base_value_for_class) for a single feature row.

    Handles both the legacy list-of-arrays format and the newer 3-D ndarray format
    returned by shap.TreeExplainer.shap_values on a multiclass XGBoost model.
    """
    sv = explainer.shap_values(X_row)
    if isinstance(sv, list):
        vec = np.asarray(sv[cls])[0]
    else:
        sv = np.asarray(sv)
        vec = sv[0, :, cls] if sv.ndim == 3 else sv[0]

    ev = explainer.expected_value
    if hasattr(ev, "__len__"):
        base = float(np.asarray(ev).ravel()[cls])
    else:
        base = float(ev)
    return vec, base


def _shap_contributions(
    explainer,
    X_row: np.ndarray,
    features: dict[str, float],
    cls: int,
    top_n: int = SHAP_TOP_N,
) -> tuple[float, list[dict]]:
    """
    Compute top-N feature contributions for the given class from the XGBoost
    explainer, ordered by absolute SHAP value. Returns (base_value, contributions).
    """
    shap_vec, base = _per_class_shap(explainer, X_row, cls)
    pairs = []
    for i, name in enumerate(MODEL_FEATURES):
        pairs.append((name, float(features[name]), float(shap_vec[i])))
    pairs.sort(key=lambda p: abs(p[2]), reverse=True)
    contributions = [
        {
            "feature":    name,
            "human_name": FEATURE_DISPLAY_NAMES.get(name, name),
            "value":      round(value, 4),
            "shap":       round(shap, 4),
        }
        for name, value, shap in pairs[:top_n]
    ]
    return base, contributions


def _write_recommendations(
    fixtures: list[dict],
    hist_df: pd.DataFrame,
    strategy: dict,
    data_health: dict | None = None,
) -> None:
    recommended_at = datetime.now(timezone.utc).isoformat()
    output = {
        "schema_version": SCHEMA_VERSION,
        "updated_at": recommended_at,
        "betting_enabled": True,
        "data_health": data_health or {},
        "fixtures": sorted(fixtures, key=lambda x: x["date"]) if fixtures else [],
    }
    out_path = OUTPUT_DIR / "recommendations.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    n_picks = sum(len(f.get("value_bets") or []) for f in fixtures)
    logger.info(
        f"\nRecommendations written to {out_path} "
        f"({n_picks} weekly pick(s))"
    )


def run_pipeline(days_ahead: int = 30) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    strategy = load_strategy()
    logger.info("Live picks: top 2–3 Home/Away disagreements per ISO week (gross EV)")

    logger.info("Loading historical data...")
    hist_df = download_fd(force_current=True)

    logger.info("Fetching understat xG data (current season refreshed)...")
    try:
        xg_df = download_us(force_current=True)
    except Exception as exc:
        logger.warning(f"Understat xG fetch failed ({exc}); relying on FotMob gap-fill.")
        xg_df = pd.DataFrame(columns=["date", "home_team", "away_team", "xg_home", "xg_away"])

    hist_df = _append_understat_results(hist_df, xg_df)

    logger.info("Merging xG (Understat, FotMob gap-fill for missing matches)...")
    keys = hist_df.rename(columns={
        "HomeTeam": "home_team", "AwayTeam": "away_team", "Date": "date"
    })
    extra_xg = fotmob_gap_xg(keys, xg_df)
    hist = _prepare_hist_with_xg(hist_df, xg_df, extra_xg)
    data_health = _xg_health(hist, understat_mod.CURRENT_FETCH_OK)
    level = logging.WARNING if (data_health["xg_coverage"] or 0) < 0.9 else logging.INFO
    logger.log(
        level,
        f"xG health: {data_health['xg_matches']}/{data_health['played_matches']} "
        f"current-season matches have xG (coverage {data_health['xg_coverage']}), "
        f"last xG {data_health['xg_last_date']}, sources {data_health['xg_sources']}, "
        f"understat_ok={data_health['understat_ok']}",
    )

    logger.info("Loading cups, UEFA, promotion, and FPL injury context...")
    ctx = load_context_tables(force_current=True)
    calendar = build_match_calendar(hist_df, ctx["europe"], ctx["cups"])
    injuries = ctx["injuries"]
    promo = ctx["promo"]

    logger.info("Building current Elo ratings...")
    elo_ratings, xg_elo_ratings = _get_current_elo_ratings(hist_df, hist)
    league_xg = current_league_xg_mu(hist)
    logger.info(f"League xG per team-match (last {LEAGUE_MU_WINDOW} matches): {league_xg:.3f}")

    logger.info("Loading trained models...")
    xgb_model, rf_model = load_models()

    logger.info("Building SHAP explainer for XGBoost component...")
    try:
        import shap
        explainer = shap.TreeExplainer(xgb_model)
    except Exception as exc:
        logger.warning(f"SHAP explainer unavailable ({exc}); explanations will be omitted.")
        explainer = None

    logger.info("Fetching upcoming fixtures from Betfair...")
    try:
        fixtures = get_upcoming_epl_fixtures(days_ahead=days_ahead)
    except Exception as exc:
        logger.warning(
            f"Betfair API unavailable ({exc}); "
            "falling back to Fotmob for fixtures (odds will be unavailable)."
        )
        fixtures = get_upcoming_fixtures_fotmob(days_ahead=days_ahead)

    if not fixtures:
        existing_path = OUTPUT_DIR / "recommendations.json"
        try:
            with open(existing_path) as f:
                existing = json.load(f)
            reused = []
            now = datetime.now(timezone.utc)
            for rec in existing.get("fixtures", []):
                date_val = rec.get("date")
                try:
                    match_time = datetime.fromisoformat(str(date_val).replace("Z", "+00:00"))
                    if match_time.tzinfo is None:
                        match_time = match_time.replace(tzinfo=timezone.utc)
                    if match_time < now:
                        continue
                except (TypeError, ValueError):
                    pass
                reused.append({
                    "home": rec["home"],
                    "away": rec["away"],
                    "date": rec["date"],
                    "betfair_odds": rec.get("betfair_odds") or {
                        "home": None, "draw": None, "away": None
                    },
                })
            if reused:
                logger.warning(
                    f"Live fixture sources unavailable; "
                    f"reusing {len(reused)} fixtures from {existing_path.name}."
                )
                fixtures = reused
        except Exception as exc:
            logger.warning(f"Could not reuse existing fixtures ({exc}).")

    if not fixtures:
        logger.warning("No upcoming fixtures found. Writing empty recommendations.")
        _write_recommendations([], hist_df, strategy, data_health)
        return

    logger.info(f"Generating predictions for {len(fixtures)} fixtures...")
    output_fixtures = []

    for fixture in fixtures:
        try:
            # Defensive: even if a collector forgets to canonicalise, make sure
            # fixture["home"]/["away"] match historical naming before lookups.
            fixture = {
                **fixture,
                "home": canonical_team_name(fixture.get("home")),
                "away": canonical_team_name(fixture.get("away")),
            }
            features = _build_fixture_features(
                fixture, elo_ratings, xg_elo_ratings, hist, hist,
                calendar=calendar, europe_df=ctx["europe"],
                promo=promo, injuries=injuries, league_xg=league_xg,
            )
            xg_missing = {
                side: _team_recent_xg_missing(hist, fixture[side])
                for side in ("home", "away")
            }
            xg_stale = max(xg_missing.values()) >= XG_STALE_MISSING
            X = np.array([[features[col] for col in MODEL_FEATURES]])
            xg_poisson = None
            poisson_row = None
            mu = league_xg
            home_adv = strategy.get("poisson_home_adv")
            poisson_w = strategy.get("poisson_weight") or 0.0
            poisson_rho = float(strategy.get("poisson_rho") or 0.0)
            if home_adv:
                rates, substituted = guarded_inputs(features, float(mu))
                if substituted:
                    logger.warning(
                        f"  {fixture['home']} vs {fixture['away']}: Poisson inputs "
                        f"{substituted} missing/implausible; using goals or league mean"
                    )
                xg_poisson = fixture_payload(*rates, float(mu), float(home_adv), rho=poisson_rho)
                if min(xg_poisson["lambda_home"], xg_poisson["lambda_away"]) <= LAMBDA_FLOOR:
                    logger.warning(
                        f"  {fixture['home']} vs {fixture['away']}: Poisson lambda at floor "
                        f"({xg_poisson['lambda_home']}, {xg_poisson['lambda_away']})"
                    )
                poisson_row = np.array([[
                    xg_poisson["probs"]["home"],
                    xg_poisson["probs"]["draw"],
                    xg_poisson["probs"]["away"],
                ]])
            proba = _ensemble_proba(
                xgb_model, rf_model, X, poisson=poisson_row, weight=poisson_w
            )[0]

            model_probs = {
                "home": round(float(proba[0]), 4),
                "draw": round(float(proba[1]), 4),
                "away": round(float(proba[2]), 4),
            }

            betfair_odds = fixture["betfair_odds"]

            date_val = fixture["date"]
            date_str = date_val.isoformat() if hasattr(date_val, "isoformat") else str(date_val)

            record = {
                "home": fixture["home"],
                "away": fixture["away"],
                "date": date_str,
                "model_probs": model_probs,
                "betfair_odds": {
                    k: round(v, 2) if v else None
                    for k, v in betfair_odds.items()
                },
                "value_bets": [],
                "data_quality": {
                    "xg_missing_last5": xg_missing,
                    "xg_stale": bool(xg_stale),
                },
            }
            if xg_stale:
                logger.warning(
                    f"  {fixture['home']} vs {fixture['away']}: recent xG missing "
                    f"{xg_missing}; excluded from weekly picks"
                )
            if xg_poisson:
                record["xg_poisson"] = xg_poisson

            # Per-fixture explanation payload (form + match context + SHAP).
            # Wrapped so any failure here doesn't block the core prediction from
            # reaching the website — we just skip the explanation for that tile.
            try:
                context = _build_fixture_context(
                    fixture["home"], fixture["away"], features, hist
                )
                record.update(context)

                if explainer is not None:
                    predicted_idx = int(np.argmax(
                        [model_probs["home"], model_probs["draw"], model_probs["away"]]
                    ))
                    base_value, contributions = _shap_contributions(
                        explainer, X, features, predicted_idx
                    )
                    record["explanation"] = {
                        "method": "shap_xgb",
                        "predicted_outcome": OUTCOME_NAMES[predicted_idx],
                        "base_value": round(base_value, 4),
                        "contributions": contributions,
                    }
            except Exception as exc:
                logger.warning(
                    f"  Explanation step failed for "
                    f"{fixture['home']} vs {fixture['away']}: {exc}"
                )

            output_fixtures.append(record)

            logger.info(
                f"  {fixture['home']} vs {fixture['away']}: "
                f"H={model_probs['home']} D={model_probs['draw']} A={model_probs['away']}"
            )

        except Exception as exc:
            logger.warning(f"  Skipping {fixture.get('home')} vs {fixture.get('away')}: {exc}")
            continue

    try:
        output_fixtures = attach_squads(output_fixtures)
    except Exception as exc:
        logger.warning(f"Fotmob squad attach failed ({exc})")

    output_fixtures = assign_weekly_picks(output_fixtures)
    n_picks = sum(len(f.get("value_bets") or []) for f in output_fixtures)
    logger.info(f"Weekly least-bad picks: {n_picks} Home/Away flag(s)")
    _write_recommendations(output_fixtures, hist_df, strategy, data_health)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run_pipeline()
