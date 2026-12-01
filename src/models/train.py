"""
Train XGBoost and Random Forest classifiers.

Tune window (2014/15–2021/22):
  walk-forward CV picks hyperparameters; out-of-fold folds pick the EV threshold
  (gross p × odds, mean-fold ROI > 0). Choices are frozen in models/strategy.json.

Holdout model: frozen HPs refit on the tune window only (paper / evaluation).
Production model: same HPs refit on all completed seasons (live site).
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from xgboost import XGBClassifier

from src.features.engineer import MODEL_FEATURES
from src.models.config import (
    MODELS_DIR,
    TEST_SEASONS,
    TRAIN_SEASONS,
    TUNE_SEASONS,
    completed_seasons,
    eval_seasons,
    format_season_range,
    load_strategy,
    normalize_season,
    save_strategy,
    tune_seasons,
)
from src.models.poisson_xg import (
    blend_proba,
    fit_dixon_coles_rho,
    fit_league_params,
    pick_blend_weight,
    proba_from_features,
)
from src.models.value_bets import pick_ev_rule_cv, threshold_sweep

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", category=UserWarning)

PROCESSED_DIR = Path(__file__).parents[2] / "data" / "processed"
OUTPUT_DIR = Path(__file__).parents[2] / "output"
N_CV_SPLITS = 5

XGB_FIXED = {
    "objective": "multi:softprob",
    "num_class": 3,
    "eval_metric": "mlogloss",
    "random_state": 42,
    "n_jobs": -1,
}

XGB_GRID = {
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [200, 400, 600],
    "min_child_weight": [1, 3],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.7, 1.0],
}

RF_GRID = {
    "n_estimators": [300, 500, 800],
    "max_depth": [None, 10, 15],
    "min_samples_leaf": [3, 5, 10],
    "max_features": ["sqrt", 0.5],
}


def _load_features() -> pd.DataFrame:
    path = PROCESSED_DIR / "features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run src/features/engineer.py first."
        )
    return pd.read_parquet(path)


def _with_norm_season(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["_season_norm"] = out["season"].map(normalize_season)
    return out


def filter_seasons(df: pd.DataFrame, seasons: set[str]) -> pd.DataFrame:
    """Return rows whose season is in `seasons`, sorted by date."""
    wanted = {normalize_season(s) for s in seasons}
    out = _with_norm_season(df)
    out = out[out["_season_norm"].isin(wanted)].drop(columns="_season_norm")
    return out.sort_values("date").reset_index(drop=True)


def _split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune-window / eval-window split (kept for evaluate.py)."""
    tune = filter_seasons(df, tune_seasons())
    held = filter_seasons(df, eval_seasons())
    logger.info(f"Tune: {len(tune)} matches | Eval: {len(held)} matches")
    return tune, held


def _jsonable_params(params: dict) -> dict:
    """Convert sklearn/numpy param values to JSON-safe Python types."""
    out = {}
    for key, value in params.items():
        if isinstance(value, (np.integer,)):
            out[key] = int(value)
        elif isinstance(value, (np.floating,)):
            out[key] = float(value)
        else:
            out[key] = value
    return out


def _xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return df[MODEL_FEATURES].fillna(0).values, df["target"].values


def _fit_xgb(X: np.ndarray, y: np.ndarray, params: dict) -> XGBClassifier:
    model = XGBClassifier(**XGB_FIXED, **params)
    model.fit(X, y)
    return model


def _fit_rf(X: np.ndarray, y: np.ndarray, params: dict) -> CalibratedClassifierCV:
    base = RandomForestClassifier(random_state=42, n_jobs=-1, **params)
    calibrated = CalibratedClassifierCV(base, method="isotonic", cv=5)
    calibrated.fit(X, y)
    return calibrated


def _tune_xgboost(X: np.ndarray, y: np.ndarray) -> dict:
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    base = XGBClassifier(**XGB_FIXED)
    logger.info("Tuning XGBoost with walk-forward CV...")
    gs = GridSearchCV(
        base, XGB_GRID, scoring="neg_log_loss",
        cv=tscv, n_jobs=-1, verbose=0, refit=True,
    )
    gs.fit(X, y)
    logger.info(f"  Best XGB params: {gs.best_params_}")
    logger.info(f"  Best CV log-loss: {-gs.best_score_:.4f}")
    return gs.best_params_


def _tune_rf(X: np.ndarray, y: np.ndarray) -> dict:
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    base = RandomForestClassifier(random_state=42, n_jobs=-1)
    logger.info("Tuning Random Forest with walk-forward CV...")
    gs = GridSearchCV(
        base, RF_GRID, scoring="neg_log_loss",
        cv=tscv, n_jobs=-1, verbose=0, refit=True,
    )
    gs.fit(X, y)
    logger.info(f"  Best RF params: {gs.best_params_}")
    logger.info(f"  Best CV log-loss: {-gs.best_score_:.4f}")
    return gs.best_params_


def _oof_ensemble_proba(
    X: np.ndarray,
    y: np.ndarray,
    xgb_params: dict,
    rf_params: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Walk-forward out-of-fold ensemble probabilities on the tune window."""
    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)
    oof = np.zeros((len(y), 3))
    filled = np.zeros(len(y), dtype=bool)
    fold_ids = np.zeros(len(y), dtype=int)
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), start=1):
        logger.info(f"  OOF fold {fold}/{N_CV_SPLITS} ({len(val_idx)} matches)")
        xgb = _fit_xgb(X[train_idx], y[train_idx], xgb_params)
        rf = RandomForestClassifier(random_state=42, n_jobs=-1, **rf_params)
        rf.fit(X[train_idx], y[train_idx])
        oof[val_idx] = (xgb.predict_proba(X[val_idx]) + rf.predict_proba(X[val_idx])) / 2.0
        filled[val_idx] = True
        fold_ids[val_idx] = fold
    return oof, filled, fold_ids


def _tree_proba(xgb_model, rf_model, X: np.ndarray) -> np.ndarray:
    return (xgb_model.predict_proba(X) + rf_model.predict_proba(X)) / 2.0


def _ensemble_proba(
    xgb_model,
    rf_model,
    X: np.ndarray,
    poisson: np.ndarray | None = None,
    weight: float | None = None,
) -> np.ndarray:
    """Tree average, optionally mixed with Poisson 1X2 using a frozen weight."""
    return blend_proba(_tree_proba(xgb_model, rf_model, X), poisson, weight)


def _select_blend_and_ev(
    tune_df: pd.DataFrame,
    xgb_params: dict,
    rf_params: dict,
) -> dict:
    """Fit Poisson μ/HA and blend weight, then pick the EV rule on OOF folds."""
    X, y = _xy(tune_df)
    logger.info("Collecting tune-window OOF probabilities for blend + EV sweep...")
    oof, filled, fold_ids = _oof_ensemble_proba(X, y, xgb_params, rf_params)
    mask = filled
    y_oof = y[mask]
    tree_oof = oof[mask]
    fold_oof = fold_ids[mask]
    tune_oof = tune_df.loc[mask].reset_index(drop=True)

    mu, home_adv = fit_league_params(tune_df)
    rho, rho_nll = fit_dixon_coles_rho(tune_df, mu, home_adv)
    poisson_all = proba_from_features(tune_df, mu, home_adv, rho=rho)
    poisson_oof = poisson_all[mask]
    weight, mix_ll = pick_blend_weight(tree_oof, poisson_oof, y_oof)
    logger.info(
        f"  Poisson μ={mu:.3f} HA={home_adv:.3f} ρ={rho:.2f} "
        f"(scoreline NLL={rho_nll:.4f}) blend_weight={weight:.2f} "
        f"(OOF log-loss={mix_ll:.4f})"
    )
    proba = blend_proba(tree_oof, poisson_oof, weight)

    odds_h = tune_oof["odds_home"].to_numpy(dtype=float)
    odds_d = tune_oof["odds_draw"].to_numpy(dtype=float)
    odds_a = tune_oof["odds_away"].to_numpy(dtype=float)

    sweep_all = threshold_sweep(proba, odds_h, odds_d, odds_a, y_oof)
    sweep_ha = threshold_sweep(
        proba, odds_h, odds_d, odds_a, y_oof, outcomes=["home", "away"]
    )

    fold_sweeps = []
    fold_payload = []
    for fold in sorted({int(f) for f in fold_oof if f > 0}):
        fm = fold_oof == fold
        fold_all = threshold_sweep(
            proba[fm], odds_h[fm], odds_d[fm], odds_a[fm], y_oof[fm]
        )
        fold_ha = threshold_sweep(
            proba[fm], odds_h[fm], odds_d[fm], odds_a[fm], y_oof[fm],
            outcomes=["home", "away"],
        )
        fold_sweeps.append((fold_all, fold_ha))
        fold_payload.append({
            "fold": fold,
            "n_matches": int(fm.sum()),
            "all_outcomes": fold_all,
            "home_away_only": fold_ha,
        })

    threshold, outcomes, chosen, enabled = pick_ev_rule_cv(fold_sweeps)
    if enabled:
        logger.info(
            f"  Frozen EV rule (mean-fold ROI): threshold={threshold} "
            f"outcomes={outcomes} "
            f"(n_bets={chosen.get('n_bets')} mean_ROI={chosen.get('flat_roi_pct')})"
        )
    else:
        logger.info(
            "  No +ROI 1X2 cell on tune-window CV (gross EV); betting_enabled=false"
        )
        threshold = None
        outcomes = []

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sweep_payload = {
        "window": "tune_oof_cv",
        "seasons": format_season_range(tune_seasons()),
        "ev": "gross",
        "all_outcomes": sweep_all,
        "home_away_only": sweep_ha,
        "folds": fold_payload,
        "selected": {
            "betting_enabled": enabled,
            "ev_threshold": threshold,
            "allowed_outcomes": outcomes if enabled else [],
            "cell": chosen,
        },
    }
    with open(OUTPUT_DIR / "threshold_sweep.json", "w") as f:
        json.dump(sweep_payload, f, indent=2)
    return {
        "ev_threshold": threshold,
        "allowed_outcomes": sorted(outcomes) if outcomes else [],
        "betting_enabled": enabled,
        "tune_sweep": sweep_payload,
        "poisson_weight": weight,
        "poisson_mu": round(mu, 4),
        "poisson_home_adv": round(home_adv, 4),
        "poisson_rho": round(rho, 4),
        "poisson_oof_log_loss": round(mix_ll, 4),
    }


def run_training(retune: bool = False, retune_blend: bool = False) -> dict:
    """Tune if needed, then fit holdout and production models."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = _load_features()
    tune_df = filter_seasons(df, tune_seasons())
    prod_df = filter_seasons(df, completed_seasons())
    eval_df = filter_seasons(df, eval_seasons())
    logger.info(
        f"Tune {format_season_range(tune_seasons())}: {len(tune_df)} | "
        f"Eval {format_season_range(eval_seasons())}: {len(eval_df)} | "
        f"Production {format_season_range(completed_seasons())}: {len(prod_df)}"
    )

    strategy = load_strategy()
    need_hp = retune or strategy.get("xgb_params") is None or strategy.get("rf_params") is None
    need_blend = (
        need_hp
        or retune_blend
        or strategy.get("poisson_weight") is None
        or strategy.get("poisson_mu") is None
    )
    if need_hp:
        X_tune, y_tune = _xy(tune_df)
        xgb_params = _jsonable_params(_tune_xgboost(X_tune, y_tune))
        rf_params = _jsonable_params(_tune_rf(X_tune, y_tune))
    else:
        xgb_params = strategy["xgb_params"]
        rf_params = strategy["rf_params"]
        logger.info("Using frozen hyperparameters from strategy.json")

    if need_blend:
        ev_block = _select_blend_and_ev(tune_df, xgb_params, rf_params)
        strategy = {
            "xgb_params": xgb_params,
            "rf_params": rf_params,
            **ev_block,
            "tune_seasons": format_season_range(tune_seasons()),
            "eval_seasons": format_season_range(eval_seasons()),
            "production_seasons": format_season_range(completed_seasons()),
        }
        save_strategy(strategy)
        logger.info(f"Strategy frozen to {MODELS_DIR / 'strategy.json'}")
    else:
        strategy["eval_seasons"] = format_season_range(eval_seasons())
        strategy["production_seasons"] = format_season_range(completed_seasons())
        save_strategy(strategy)

    X_tune, y_tune = _xy(tune_df)
    logger.info("Fitting holdout model on tune window...")
    holdout_xgb = _fit_xgb(X_tune, y_tune, xgb_params)
    holdout_rf = _fit_rf(X_tune, y_tune, rf_params)
    joblib.dump(holdout_xgb, MODELS_DIR / "holdout_xgb.joblib")
    joblib.dump(holdout_rf, MODELS_DIR / "holdout_rf.joblib")

    X_prod, y_prod = _xy(prod_df)
    logger.info("Fitting production model on all completed seasons...")
    prod_xgb = _fit_xgb(X_prod, y_prod, xgb_params)
    prod_rf = _fit_rf(X_prod, y_prod, rf_params)
    joblib.dump(prod_xgb, MODELS_DIR / "xgb_model.joblib")
    joblib.dump(prod_rf, MODELS_DIR / "rf_model.joblib")
    logger.info("Models saved to models/")

    return {
        "xgb_model": prod_xgb,
        "rf_model": prod_rf,
        "holdout_xgb": holdout_xgb,
        "holdout_rf": holdout_rf,
        "train_df": tune_df,
        "test_df": eval_df,
        "strategy": strategy,
    }


def load_models() -> tuple:
    """Load the production models used by the live pipeline."""
    return (
        joblib.load(MODELS_DIR / "xgb_model.joblib"),
        joblib.load(MODELS_DIR / "rf_model.joblib"),
    )


def load_holdout_models() -> tuple:
    """Load the tune-window holdout models used for the paper."""
    return (
        joblib.load(MODELS_DIR / "holdout_xgb.joblib"),
        joblib.load(MODELS_DIR / "holdout_rf.joblib"),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="Fit holdout and production models")
    parser.add_argument(
        "--retune",
        action="store_true",
        help="Re-run hyperparameter search, Poisson blend, and EV sweep",
    )
    parser.add_argument(
        "--retune-blend",
        action="store_true",
        help="Re-fit Poisson μ/HA, blend weight, and EV rule; keep frozen tree HPs",
    )
    args = parser.parse_args()
    run_training(retune=args.retune, retune_blend=args.retune_blend)
    logger.info("Training complete.")
