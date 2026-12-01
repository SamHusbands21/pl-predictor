"""
Going-forward closing-line-value ledger.

Each live value bet is recorded at the odds we would have taken. After the
match appears in football-data (BFEH/BFED/BFEA closing exchange odds) we
settle CLV = odds_taken / close_odds - 1.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

ROOT = Path(__file__).parents[2]
LEDGER_PATH = ROOT / "output" / "clv_ledger.jsonl"

CLOSE_COLS = {"home": "BFEH", "draw": "BFED", "away": "BFEA"}


def _row_key(row: dict) -> tuple[str, str, str, str]:
    return (
        str(row.get("home", "")),
        str(row.get("away", "")),
        str(row.get("date", ""))[:10],
        str(row.get("outcome", "")),
    )


def load_ledger(path: Path = LEDGER_PATH) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_ledger(rows: list[dict], path: Path = LEDGER_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")


def append_value_bets(
    fixtures: list[dict],
    recommended_at: str | None = None,
    path: Path = LEDGER_PATH,
) -> int:
    """Append new flagged value bets. Returns the number of rows added."""
    rows = load_ledger(path)
    seen = {_row_key(r) for r in rows}
    stamp = recommended_at or datetime.now(timezone.utc).isoformat()
    added = 0
    for fixture in fixtures:
        home = fixture.get("home")
        away = fixture.get("away")
        date_str = str(fixture.get("date", ""))
        odds = fixture.get("betfair_odds") or {}
        probs = fixture.get("model_probs") or {}
        for vb in fixture.get("value_bets") or []:
            outcome = vb.get("outcome")
            key = (home, away, date_str[:10], outcome)
            if key in seen:
                continue
            taken = vb.get("odds")
            if taken is None:
                taken = odds.get(outcome)
            if taken is None:
                continue
            rows.append({
                "recommended_at": stamp,
                "home": home,
                "away": away,
                "date": date_str,
                "outcome": outcome,
                "p_model": vb.get("p_model", probs.get(outcome)),
                "odds_taken": float(taken),
                "ev": vb.get("ev"),
                "close_odds": None,
                "clv_pct": None,
                "settled_at": None,
            })
            seen.add(key)
            added += 1
    if added:
        _write_ledger(rows, path)
        logger.info(f"  CLV ledger: appended {added} open bet(s)")
    return added


def settle(hist_df: pd.DataFrame, path: Path = LEDGER_PATH) -> int:
    """Fill close_odds / clv_pct for rows whose match is in football-data."""
    rows = load_ledger(path)
    if not rows or hist_df is None or hist_df.empty:
        return 0

    from src.features.team_names import canonical_team_name

    hist = hist_df.copy()
    home_col = "HomeTeam" if "HomeTeam" in hist.columns else "home_team"
    away_col = "AwayTeam" if "AwayTeam" in hist.columns else "away_team"
    date_col = "Date" if "Date" in hist.columns else "date"
    hist["_d"] = pd.to_datetime(hist[date_col]).dt.strftime("%Y-%m-%d")
    hist["_home"] = hist[home_col].map(canonical_team_name)
    hist["_away"] = hist[away_col].map(canonical_team_name)
    index = {
        (r["_home"], r["_away"], r["_d"]): r
        for r in hist.to_dict("records")
    }

    settled = 0
    now = datetime.now(timezone.utc).isoformat()
    for row in rows:
        if row.get("settled_at") and row.get("close_odds") is not None:
            continue
        match = index.get((row["home"], row["away"], str(row.get("date", ""))[:10]))
        if match is None:
            continue
        col = CLOSE_COLS.get(row.get("outcome"))
        close = match.get(col) if col else None
        try:
            close_f = float(close)
        except (TypeError, ValueError):
            continue
        if close_f <= 1.0:
            continue
        taken = float(row["odds_taken"])
        row["close_odds"] = round(close_f, 2)
        row["clv_pct"] = round((taken / close_f - 1.0) * 100, 2)
        row["settled_at"] = now
        settled += 1

    if settled:
        _write_ledger(rows, path)
        logger.info(f"  CLV ledger: settled {settled} bet(s)")
    return settled


def summarize(path: Path = LEDGER_PATH) -> dict:
    rows = load_ledger(path)
    open_rows = [r for r in rows if r.get("clv_pct") is None]
    settled = [r for r in rows if r.get("clv_pct") is not None]
    mean_clv = None
    if settled:
        mean_clv = round(sum(r["clv_pct"] for r in settled) / len(settled), 2)
    return {
        "n_open": len(open_rows),
        "n_settled": len(settled),
        "mean_clv_pct": mean_clv,
    }
