"""
Poisson xG goal model with an optional Dixon–Coles low-score correction.

Expected goals come from pre-match 10-game rolling xG attack/defense versus
a frozen tune-window league mean and home-advantage multiplier. Scorelines
are Poisson, truncated at 8 goals and renormalised. ρ is fitted on the
tune window only.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

MAX_GOALS = 8
LAMBDA_FLOOR = 0.20
MIN_RATE_XG = 0.30
BLEND_WEIGHTS = [round(i * 0.05, 2) for i in range(21)]  # 0.00–1.00
RHO_GRID = [round(-0.20 + i * 0.01, 2) for i in range(41)]  # −0.20–0.20
POISSON_XG_COLS = ("home_xgf_10", "home_xga_10", "away_xgf_10", "away_xga_10")


def _rate_ratio(value: float, mu: float) -> float:
    """Attack/defense vs league mean; missing or zero xG → 1.0 (average)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 1.0
    if math.isnan(v) or v <= 0 or mu <= 0:
        return 1.0
    return v / mu


def guarded_inputs(features: dict, mu: float) -> tuple[list[float], list[str]]:
    """
    The four xG10 inputs for live lambdas. A missing or implausibly low value
    (below MIN_RATE_XG — no PL side averages that over 10 games) is replaced by
    the matching rolling goals rate, else the league mean. Returns the values
    and the names of any substituted inputs.
    """
    values, substituted = [], []
    for col in POISSON_XG_COLS:
        side, stat = col.split("_", 1)
        v = features.get(col)
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = float("nan")
        if math.isnan(v) or v < MIN_RATE_XG:
            goals = features.get(f"{side}_{'gf' if stat.startswith('xgf') else 'ga'}_5")
            try:
                goals = float(goals)
            except (TypeError, ValueError):
                goals = float("nan")
            v = goals if not math.isnan(goals) and goals >= MIN_RATE_XG else mu
            substituted.append(col)
        values.append(v)
    return values, substituted


def lambdas(
    home_xgf_10: float,
    home_xga_10: float,
    away_xgf_10: float,
    away_xga_10: float,
    mu: float,
    home_adv: float,
) -> tuple[float, float]:
    att_home = _rate_ratio(home_xgf_10, mu)
    def_away = _rate_ratio(away_xga_10, mu)
    att_away = _rate_ratio(away_xgf_10, mu)
    def_home = _rate_ratio(home_xga_10, mu)
    # mu is venue-neutral; split it so home/away means average back to mu
    mu_home = 2.0 * mu * home_adv / (1.0 + home_adv)
    mu_away = 2.0 * mu / (1.0 + home_adv)
    lam_home = max(LAMBDA_FLOOR, mu_home * att_home * def_away)
    lam_away = max(LAMBDA_FLOOR, mu_away * att_away * def_home)
    return lam_home, lam_away


def row_mu(row: dict, mu: float) -> float:
    """Per-match league xG mean (rolling, pre-match) if present, else the fitted mu."""
    try:
        v = float(row.get("league_xg_mu"))
    except (TypeError, ValueError):
        return mu
    return v if math.isfinite(v) and v > 0 else mu


def _pmf(lam: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    k = np.arange(max_goals + 1, dtype=float)
    logp = -lam + k * np.log(lam) - np.array([math.lgamma(i + 1) for i in range(max_goals + 1)])
    p = np.exp(logp)
    total = p.sum()
    if total <= 0:
        p = np.zeros_like(p)
        p[0] = 1.0
        return p
    return p / total


def _tau(home_goals: int, away_goals: int, lam_home: float, lam_away: float, rho: float) -> float:
    if home_goals == 0 and away_goals == 0:
        return 1.0 - lam_home * lam_away * rho
    if home_goals == 1 and away_goals == 0:
        return 1.0 + lam_home * rho
    if home_goals == 0 and away_goals == 1:
        return 1.0 + lam_away * rho
    if home_goals == 1 and away_goals == 1:
        return 1.0 - rho
    return 1.0


def apply_dixon_coles(
    grid: np.ndarray,
    lam_home: float,
    lam_away: float,
    rho: float,
) -> np.ndarray:
    if not rho:
        return grid
    out = grid.copy()
    for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
        if i < out.shape[0] and j < out.shape[1]:
            out[i, j] *= max(_tau(i, j, lam_home, lam_away, rho), 1e-12)
    out = np.maximum(out, 0.0)
    total = out.sum()
    if total <= 0:
        return grid
    return out / total


def scoreline_matrix(
    lam_home: float,
    lam_away: float,
    max_goals: int = MAX_GOALS,
    rho: float = 0.0,
) -> np.ndarray:
    grid = np.outer(_pmf(lam_home, max_goals), _pmf(lam_away, max_goals))
    return apply_dixon_coles(grid, lam_home, lam_away, rho)


def outcome_probs(
    lam_home: float,
    lam_away: float,
    max_goals: int = MAX_GOALS,
    rho: float = 0.0,
) -> np.ndarray:
    grid = scoreline_matrix(lam_home, lam_away, max_goals, rho=rho)
    ih, ia = np.indices(grid.shape)
    return np.array([
        float(grid[ih > ia].sum()),
        float(grid[ih == ia].sum()),
        float(grid[ih < ia].sum()),
    ], dtype=float)


def extra_markets(
    lam_home: float,
    lam_away: float,
    max_goals: int = MAX_GOALS,
    rho: float = 0.0,
) -> dict:
    """BTTS and over 2.5 from the truncated Poisson grid."""
    grid = scoreline_matrix(lam_home, lam_away, max_goals, rho=rho)
    ih, ia = np.indices(grid.shape)
    return {
        "btts": round(float(grid[(ih > 0) & (ia > 0)].sum()), 4),
        "over_25": round(float(grid[(ih + ia) >= 3].sum()), 4),
    }


def top_scorelines(
    lam_home: float,
    lam_away: float,
    n: int = 6,
    max_goals: int = MAX_GOALS,
    rho: float = 0.0,
) -> list[dict]:
    grid = scoreline_matrix(lam_home, lam_away, max_goals, rho=rho)
    flat = [
        (int(i), int(j), float(grid[i, j]))
        for i in range(grid.shape[0])
        for j in range(grid.shape[1])
    ]
    flat.sort(key=lambda row: row[2], reverse=True)
    return [
        {"home": h, "away": a, "p": round(p, 4)}
        for h, a, p in flat[:n]
    ]


def fit_league_params(df: pd.DataFrame) -> tuple[float, float]:
    """Tune-window μ (mean xG) and HA = mean(xg_home) / mean(xg_away)."""
    xgh = pd.to_numeric(df.get("xg_home"), errors="coerce")
    xga = pd.to_numeric(df.get("xg_away"), errors="coerce")
    mask = (xgh > 0) & (xga > 0)
    if mask.sum() == 0:
        return 1.35, 1.30
    home = xgh[mask].to_numpy(dtype=float)
    away = xga[mask].to_numpy(dtype=float)
    mu = float(np.mean(np.concatenate([home, away])))
    ha = float(home.mean() / away.mean()) if away.mean() > 0 else 1.30
    return mu, ha


def lambdas_from_row(row: pd.Series, mu: float, home_adv: float) -> tuple[float, float]:
    return lambdas(
        row.get("home_xgf_10"),
        row.get("home_xga_10"),
        row.get("away_xgf_10"),
        row.get("away_xga_10"),
        row_mu(row, mu),
        home_adv,
    )


def proba_from_features(
    df: pd.DataFrame,
    mu: float,
    home_adv: float,
    rho: float = 0.0,
) -> np.ndarray:
    out = np.zeros((len(df), 3), dtype=float)
    for i, row in enumerate(df.to_dict("records")):
        lam_h, lam_a = lambdas(
            row.get("home_xgf_10"),
            row.get("home_xga_10"),
            row.get("away_xgf_10"),
            row.get("away_xga_10"),
            row_mu(row, mu),
            home_adv,
        )
        out[i] = outcome_probs(lam_h, lam_a, rho=rho)
    return out


def fit_dixon_coles_rho(
    df: pd.DataFrame,
    mu: float,
    home_adv: float,
    rhos: list[float] | None = None,
) -> tuple[float, float]:
    """Tune-window MLE of Dixon–Coles ρ from observed scorelines."""
    if rhos is None:
        rhos = RHO_GRID
    records = []
    for row in df.to_dict("records"):
        try:
            gh = int(row.get("fthg"))
            ga = int(row.get("ftag"))
        except (TypeError, ValueError):
            continue
        if gh < 0 or ga < 0:
            continue
        lam_h, lam_a = lambdas(
            row.get("home_xgf_10"),
            row.get("home_xga_10"),
            row.get("away_xgf_10"),
            row.get("away_xga_10"),
            row_mu(row, mu),
            home_adv,
        )
        records.append((lam_h, lam_a, min(gh, MAX_GOALS), min(ga, MAX_GOALS)))
    if not records:
        return 0.0, float("inf")

    best_rho, best_nll = 0.0, float("inf")
    for rho in rhos:
        nll = 0.0
        for lam_h, lam_a, gh, ga in records:
            grid = scoreline_matrix(lam_h, lam_a, rho=rho)
            nll -= math.log(max(float(grid[gh, ga]), 1e-12))
        if nll < best_nll:
            best_nll = nll
            best_rho = float(rho)
    return best_rho, best_nll / len(records)


def pick_blend_weight(
    tree_proba: np.ndarray,
    poisson_proba: np.ndarray,
    y: np.ndarray,
    weights: list[float] | None = None,
) -> tuple[float, float]:
    """Return (best_w, best_log_loss) on a 0.05 grid."""
    if weights is None:
        weights = BLEND_WEIGHTS
    best_w, best_ll = 0.0, float("inf")
    for w in weights:
        mixed = (1.0 - w) * tree_proba + w * poisson_proba
        mixed = np.clip(mixed, 1e-12, 1.0)
        mixed = mixed / mixed.sum(axis=1, keepdims=True)
        ll = float(log_loss(y, mixed, labels=[0, 1, 2]))
        if ll < best_ll:
            best_ll = ll
            best_w = float(w)
    return best_w, best_ll


def blend_proba(
    tree_proba: np.ndarray,
    poisson_proba: np.ndarray | None,
    weight: float | None,
) -> np.ndarray:
    if poisson_proba is None or not weight:
        return tree_proba
    mixed = (1.0 - float(weight)) * tree_proba + float(weight) * poisson_proba
    mixed = np.clip(mixed, 1e-12, 1.0)
    return mixed / mixed.sum(axis=1, keepdims=True)


def fixture_payload(
    home_xgf_10: float,
    home_xga_10: float,
    away_xgf_10: float,
    away_xga_10: float,
    mu: float,
    home_adv: float,
    rho: float = 0.0,
) -> dict:
    lam_h, lam_a = lambdas(
        home_xgf_10, home_xga_10, away_xgf_10, away_xga_10, mu, home_adv
    )
    probs = outcome_probs(lam_h, lam_a, rho=rho)
    extras = extra_markets(lam_h, lam_a, rho=rho)
    return {
        "lambda_home": round(float(lam_h), 2),
        "lambda_away": round(float(lam_a), 2),
        "probs": {
            "home": round(float(probs[0]), 4),
            "draw": round(float(probs[1]), 4),
            "away": round(float(probs[2]), 4),
        },
        "scorelines": top_scorelines(lam_h, lam_a, n=6, rho=rho),
        "btts": extras["btts"],
        "over_25": extras["over_25"],
    }
