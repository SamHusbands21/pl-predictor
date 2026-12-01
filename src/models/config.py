"""
Season windows and frozen betting strategy.

Tune window is fixed (2014/15–2021/22). Eval and production windows roll
forward each July: completed seasons are those that started before the
currently active season.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

MODELS_DIR = Path(__file__).parents[2] / "models"
STRATEGY_PATH = MODELS_DIR / "strategy.json"

FIRST_SEASON_START = 2014
TUNE_END_START = 2021  # last season in the tune window is 2021/22

DEFAULT_EV_THRESHOLD = 1.25
DEFAULT_ALLOWED_OUTCOMES = ["away", "home"]


def current_season_start(today: date | None = None) -> int:
    """Return the start year of the currently active PL season."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_label(year_start: int) -> str:
    return f"{year_start}/{year_start + 1}"


def normalize_season(value: str) -> str:
    """Normalise '2014/15' or '2014/2015' to '2014/2015'."""
    parts = str(value).split("/")
    if len(parts) != 2:
        return str(value)
    start = int(parts[0])
    end = parts[1]
    if len(end) == 2:
        return f"{start}/{start + 1}"
    return f"{start}/{int(end)}"


def short_season(value: str) -> str:
    parts = normalize_season(value).split("/")
    return f"{parts[0]}/{parts[1][-2:]}" if len(parts) == 2 else str(value)


def format_season_range(seasons: list[str] | set[str]) -> str:
    labels = sorted({normalize_season(s) for s in seasons})
    if not labels:
        return "unknown"
    return f"{short_season(labels[0])}–{short_season(labels[-1])}"


def tune_seasons() -> set[str]:
    return {season_label(year) for year in range(FIRST_SEASON_START, TUNE_END_START + 1)}


def completed_seasons(today: date | None = None) -> set[str]:
    """All finished seasons (excludes the currently active one)."""
    return {
        season_label(year)
        for year in range(FIRST_SEASON_START, current_season_start(today))
    }


def eval_seasons(today: date | None = None) -> set[str]:
    """Completed seasons after the tune window."""
    return completed_seasons(today) - tune_seasons()


def load_strategy() -> dict:
    """Load frozen HPs and EV rule, or safe defaults if not tuned yet."""
    if not STRATEGY_PATH.exists():
        return {
            "xgb_params": None,
            "rf_params": None,
            "ev_threshold": DEFAULT_EV_THRESHOLD,
            "allowed_outcomes": list(DEFAULT_ALLOWED_OUTCOMES),
            "betting_enabled": True,
            "poisson_weight": 0.0,
            "poisson_mu": None,
            "poisson_home_adv": None,
            "poisson_rho": 0.0,
        }
    with open(STRATEGY_PATH) as f:
        data = json.load(f)
    data.setdefault("ev_threshold", DEFAULT_EV_THRESHOLD)
    data.setdefault("allowed_outcomes", list(DEFAULT_ALLOWED_OUTCOMES))
    data.setdefault("betting_enabled", True)
    data.setdefault("poisson_weight", 0.0)
    data.setdefault("poisson_mu", None)
    data.setdefault("poisson_home_adv", None)
    data.setdefault("poisson_rho", 0.0)
    return data


def save_strategy(data: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(STRATEGY_PATH, "w") as f:
        json.dump(data, f, indent=2)


# Convenience constants (recomputed at import; eval/production roll in July)
TUNE_SEASONS = tune_seasons()
# Backward-compatible aliases used by older call sites
TRAIN_SEASONS = TUNE_SEASONS
TEST_SEASONS = eval_seasons()
