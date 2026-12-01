"""
Human-readable names for model features.

Shared between `src/models/evaluate.py` (global SHAP plot) and
`src/pipeline/live.py` (per-fixture SHAP contributions in recommendations.json).
"""

from __future__ import annotations

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "elo_home":          "Home Elo rating",
    "elo_away":          "Away Elo rating",
    "elo_diff":          "Elo difference (Home − Away)",
    "xg_elo_home":       "Home xG-Elo rating",
    "xg_elo_away":       "Away xG-Elo rating",
    "xg_elo_diff":       "xG-Elo difference (Home − Away)",
    "home_ppg_5":        "Home pts/game (last 5)",
    "home_ppg_10":       "Home pts/game (last 10)",
    "away_ppg_5":        "Away pts/game (last 5)",
    "away_ppg_10":       "Away pts/game (last 10)",
    "home_xgf_5":        "Home xG for (last 5)",
    "home_xga_5":        "Home xG against (last 5)",
    "away_xgf_5":        "Away xG for (last 5)",
    "away_xga_5":        "Away xG against (last 5)",
    "home_xgf_10":       "Home xG for (last 10)",
    "home_xga_10":       "Home xG against (last 10)",
    "away_xgf_10":       "Away xG for (last 10)",
    "away_xga_10":       "Away xG against (last 10)",
    "home_gf_5":         "Home goals for (last 5)",
    "home_ga_5":         "Home goals against (last 5)",
    "away_gf_5":         "Away goals for (last 5)",
    "away_ga_5":         "Away goals against (last 5)",
    "home_days_rest":    "Home days since last match",
    "away_days_rest":    "Away days since last match",
    "h2h_home_win_rate": "H2H home win rate (last 5 meetings)",
    "home_promoted":     "Home promoted this season",
    "away_promoted":     "Away promoted this season",
    "home_euro_hangover": "Home European hangover",
    "away_euro_hangover": "Away European hangover",
    "home_euro_days":    "Home days since UEFA match",
    "away_euro_days":    "Away days since UEFA match",
    "home_inj_count":    "Home first-team injuries",
    "away_inj_count":    "Away first-team injuries",
    "home_key_out":      "Home key player out",
    "away_key_out":      "Away key player out",
}


def display_name(feature: str) -> str:
    """Return the human-readable name for a feature, falling back to the raw key."""
    return FEATURE_DISPLAY_NAMES.get(feature, feature)
