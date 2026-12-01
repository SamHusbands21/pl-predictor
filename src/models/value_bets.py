"""Value-bet identification, weekly picks, and EV-threshold sweep.

Live flags and holdout ROI use gross EV (p × decimal odds). Flat P&L ignores
commission: a win pays odds − 1. Kelly still uses Betfair net odds as a
conservative stake size.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MAX_KELLY = 0.25
COMMISSION = 0.05
EV_THRESHOLDS = [round(1.00 + i * 0.05, 2) for i in range(1, 11)]  # 1.05–1.50
# ~50 bets per tune-window season × 8 seasons
MIN_TUNE_OOF_BETS = 400
WEEKLY_PICKS = 3
HIGH_EV = 1.40
HIGH_WEEK_TOP_EV = 1.25


def gross_ev(p: float, odds: float) -> float:
    return p * odds


def net_odds(odds: float, commission: float = COMMISSION) -> float:
    """Decimal odds after Betfair commission on net winnings."""
    return 1.0 + (odds - 1.0) * (1.0 - commission)


def commission_ev(p: float, odds: float, commission: float = COMMISSION) -> float:
    return p * net_odds(odds, commission)


def kelly_fraction(p: float, odds: float, commission: float = COMMISSION) -> float:
    net = net_odds(odds, commission)
    if net <= 1.0:
        return 0.0
    return min(MAX_KELLY, (p * net - 1.0) / (net - 1.0))


def iso_week_key(date_val) -> tuple[int, int]:
    iso = pd.Timestamp(date_val).isocalendar()
    return int(iso.year), int(iso.week)


def edge_tag(ev: float, rank: int) -> str:
    if ev >= HIGH_EV or (rank == 1 and ev >= HIGH_WEEK_TOP_EV):
        return "high"
    return "medium"


def weekly_ha_picks(
    dates,
    proba: np.ndarray,
    odds_home: np.ndarray,
    odds_away: np.ndarray,
    y_true: np.ndarray | None = None,
    per_week: int = WEEKLY_PICKS,
) -> pd.DataFrame:
    """Top 2–3 Home/Away sides per ISO week by gross EV. Flat return ignores commission."""
    candidates: list[dict] = []
    for i in range(len(dates)):
        week = iso_week_key(dates[i])
        for cls, outcome, odds in (
            (0, "home", odds_home[i]),
            (2, "away", odds_away[i]),
        ):
            p = float(proba[i, cls])
            try:
                o = float(odds)
            except (TypeError, ValueError):
                continue
            if np.isnan(o) or o <= 1.0 or p <= 0:
                continue
            ev = gross_ev(p, o)
            kelly = kelly_fraction(p, o)
            won = None
            flat_return = None
            kelly_return = None
            if y_true is not None:
                won = int(y_true[i] == cls)
                flat_return = (o - 1.0) if won else -1.0
                kelly_return = kelly * (o - 1.0) if won else -kelly
            candidates.append({
                "match_idx": i,
                "week": week,
                "outcome": outcome,
                "p_model": round(p, 4),
                "odds": round(o, 2),
                "ev": round(float(ev), 4),
                "kelly_fraction": round(float(kelly), 4),
                "won": won,
                "flat_return": None if flat_return is None else round(float(flat_return), 4),
                "kelly_return": None if kelly_return is None else round(float(kelly_return), 4),
            })

    by_week: dict[tuple[int, int], list[dict]] = {}
    for row in candidates:
        by_week.setdefault(row["week"], []).append(row)

    picks = []
    for rows in by_week.values():
        rows.sort(key=lambda r: r["ev"], reverse=True)
        for rank, row in enumerate(rows[:per_week], start=1):
            picked = dict(row)
            picked["week_rank"] = rank
            picked["edge"] = edge_tag(picked["ev"], rank)
            picks.append(picked)
    return pd.DataFrame(picks)


def assign_weekly_picks(fixtures: list[dict], per_week: int = WEEKLY_PICKS) -> list[dict]:
    """Attach top 2–3 Home/Away disagreements per ISO week onto live fixtures."""
    for fixture in fixtures:
        fixture["value_bets"] = []

    candidates = []
    for idx, fixture in enumerate(fixtures):
        if fixture.get("data_quality", {}).get("xg_stale"):
            continue
        week = iso_week_key(fixture.get("date"))
        probs = fixture.get("model_probs") or {}
        odds = fixture.get("betfair_odds") or {}
        for outcome in ("home", "away"):
            p = probs.get(outcome, 0.0)
            o = odds.get(outcome)
            if o is None or o <= 1.0 or not p:
                continue
            ev = gross_ev(p, o)
            candidates.append({
                "outcome": outcome,
                "p_model": round(float(p), 4),
                "odds": round(float(o), 2),
                "ev": round(float(ev), 4),
                "kelly_fraction": round(float(kelly_fraction(p, o)), 4),
                "_idx": idx,
                "_week": week,
            })

    by_week: dict[tuple[int, int], list[dict]] = {}
    for row in candidates:
        by_week.setdefault(row["_week"], []).append(row)

    for rows in by_week.values():
        rows.sort(key=lambda r: r["ev"], reverse=True)
        for rank, row in enumerate(rows[:per_week], start=1):
            fixtures[row["_idx"]]["value_bets"].append({
                "outcome": row["outcome"],
                "p_model": row["p_model"],
                "odds": row["odds"],
                "ev": row["ev"],
                "kelly_fraction": row["kelly_fraction"],
                "edge": edge_tag(row["ev"], rank),
                "week_rank": rank,
            })

    for fixture in fixtures:
        fixture["value_bets"].sort(key=lambda x: x["ev"], reverse=True)
    return fixtures


def value_bets(
    proba: np.ndarray,
    odds_home: np.ndarray,
    odds_draw: np.ndarray,
    odds_away: np.ndarray,
    y_true: np.ndarray,
    threshold: float = 1.0,
) -> pd.DataFrame:
    """Identify value bets using gross EV and gross flat P&L."""
    outcomes = ["home", "draw", "away"]
    odds_arr = np.stack([odds_home, odds_draw, odds_away], axis=1)

    rows = []
    for i in range(len(y_true)):
        for cls, outcome in enumerate(outcomes):
            p = proba[i, cls]
            o = odds_arr[i, cls]
            if np.isnan(o) or o <= 1.0:
                continue
            ev = gross_ev(p, o)
            if ev < threshold:
                continue
            kelly = kelly_fraction(p, o)
            won = int(y_true[i] == cls)
            profit = o - 1.0
            flat_return = profit if won else -1.0
            kelly_return = kelly * profit if won else -kelly
            rows.append({
                "match_idx": i,
                "outcome": outcome,
                "p_model": round(float(p), 4),
                "odds": round(float(o), 2),
                "ev": round(float(ev), 4),
                "kelly_fraction": round(float(kelly), 4),
                "won": won,
                "flat_return": round(float(flat_return), 4),
                "kelly_return": round(float(kelly_return), 4),
            })
    return pd.DataFrame(rows)


def threshold_sweep(
    proba: np.ndarray,
    odds_h: np.ndarray,
    odds_d: np.ndarray,
    odds_a: np.ndarray,
    y_true: np.ndarray,
    thresholds: list[float] | None = None,
    outcomes: list[str] | None = None,
) -> list[dict]:
    """Compute gross flat ROI and bet count at each EV threshold."""
    if thresholds is None:
        thresholds = EV_THRESHOLDS

    all_bets = value_bets(proba, odds_h, odds_d, odds_a, y_true, threshold=1.0)
    if outcomes is not None and not all_bets.empty:
        all_bets = all_bets[all_bets["outcome"].isin(outcomes)]

    rows = []
    for t in thresholds:
        bets = all_bets[all_bets["ev"] >= t] if not all_bets.empty else all_bets
        if bets is None or len(bets) == 0:
            rows.append({
                "ev_threshold": t, "n_bets": 0,
                "flat_roi_pct": None, "flat_pnl": None,
                "win_rate_pct": None, "kelly_sharpe": None,
            })
            continue
        flat_returns = bets["flat_return"].values
        kelly_returns = bets["kelly_return"].values
        n = len(bets)
        kelly_sharpe = (
            kelly_returns.mean() / (kelly_returns.std() + 1e-9) * np.sqrt(n)
        )
        rows.append({
            "ev_threshold": t,
            "n_bets": n,
            "flat_roi_pct": round(float(flat_returns.sum() / n * 100), 2),
            "flat_pnl": round(float(flat_returns.sum()), 2),
            "win_rate_pct": round(float(bets["won"].mean() * 100), 1),
            "kelly_sharpe": round(float(kelly_sharpe), 3),
        })
    return rows


def pick_ev_rule(
    sweep_all: list[dict],
    sweep_ha: list[dict],
    min_bets: int = MIN_TUNE_OOF_BETS,
) -> tuple[float | None, list[str], dict, bool]:
    """
    Pooled-OOF selection: cells with gross flat ROI > 0 and at least `min_bets`.
    Home/away-only wins ties. If nothing is +ROI, betting is paused.
    """
    candidates = []
    for label, rows, outcomes in (
        ("all", sweep_all, ["home", "draw", "away"]),
        ("home_away", sweep_ha, ["home", "away"]),
    ):
        for row in rows:
            roi = row["flat_roi_pct"]
            if row["n_bets"] < min_bets or roi is None or roi <= 0:
                continue
            prefer_ha = 1 if label == "home_away" else 0
            candidates.append((roi, prefer_ha, row["ev_threshold"], outcomes, row))

    if not candidates:
        return None, ["away", "home"], {"n_bets": 0, "flat_roi_pct": None}, False

    roi, _, threshold, outcomes, row = max(candidates, key=lambda c: (c[0], c[1]))
    return float(threshold), list(outcomes), row, True


def pick_ev_rule_cv(
    fold_sweeps: list[tuple[list[dict], list[dict]]],
    min_bets: int = MIN_TUNE_OOF_BETS,
) -> tuple[float | None, list[str], dict, bool]:
    """
    Walk-forward selection: best mean fold ROI, requiring mean ROI > 0 and
    enough total validation bets. Home/away-only wins ties.
    """
    aggregated: dict[tuple[str, float], dict] = {}
    for sweep_all, sweep_ha in fold_sweeps:
        for label, rows, outcomes in (
            ("all", sweep_all, ["home", "draw", "away"]),
            ("home_away", sweep_ha, ["home", "away"]),
        ):
            for row in rows:
                key = (label, float(row["ev_threshold"]))
                cell = aggregated.setdefault(key, {
                    "label": label,
                    "outcomes": outcomes,
                    "ev_threshold": row["ev_threshold"],
                    "fold_rois": [],
                    "n_bets": 0,
                    "flat_pnl": 0.0,
                })
                cell["n_bets"] += int(row.get("n_bets") or 0)
                if row.get("flat_pnl") is not None:
                    cell["flat_pnl"] += float(row["flat_pnl"])
                if row.get("flat_roi_pct") is not None and row.get("n_bets"):
                    cell["fold_rois"].append(float(row["flat_roi_pct"]))

    candidates = []
    for cell in aggregated.values():
        rois = cell["fold_rois"]
        if not rois or cell["n_bets"] < min_bets:
            continue
        mean_roi = float(np.mean(rois))
        if mean_roi <= 0:
            continue
        prefer_ha = 1 if cell["label"] == "home_away" else 0
        summary = {
            "ev_threshold": cell["ev_threshold"],
            "n_bets": cell["n_bets"],
            "flat_roi_pct": round(mean_roi, 2),
            "flat_pnl": round(cell["flat_pnl"], 2),
            "n_folds": len(rois),
            "fold_rois": [round(r, 2) for r in rois],
        }
        candidates.append((mean_roi, prefer_ha, cell["ev_threshold"], cell["outcomes"], summary))

    if not candidates:
        return None, ["away", "home"], {"n_bets": 0, "flat_roi_pct": None}, False

    mean_roi, _, threshold, outcomes, row = max(candidates, key=lambda c: (c[0], c[1]))
    return float(threshold), list(outcomes), row, True
