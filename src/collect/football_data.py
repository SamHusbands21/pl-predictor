"""
Download historical Premier League match data from football-data.co.uk.

Each season CSV includes results, shots, and Betfair exchange closing odds
(columns BFEH, BFED, BFEA for home/draw/away).

Seasons available from 1993/94 onward; we collect from 2014/15 to align
with understat xG coverage.
"""

from __future__ import annotations

import io
import time
import logging
from datetime import date
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).parents[2] / "data" / "raw" / "football_data"
BASE_URL = "https://www.football-data.co.uk/mmz4281"
FIRST_SEASON_START = 2014


def _current_year() -> int:
    """Return the start year of the currently active PL season."""
    today = date.today()
    # PL runs Aug–May; from July onward we're in the new season
    return today.year if today.month >= 7 else today.year - 1


def _season_code(year_start: int) -> str:
    """football-data.co.uk uses YYZZ, e.g. 1415 for 2014/15."""
    return f"{year_start % 100:02d}{(year_start + 1) % 100:02d}"


def _all_seasons() -> list[str]:
    """Season codes from 2014/15 through the current season."""
    return [_season_code(year) for year in range(FIRST_SEASON_START, _current_year() + 1)]


# Season codes: football-data.co.uk uses YYZZ format e.g. 1415 for 2014/15
SEASONS = _all_seasons()

COLS_KEEP = [
    "Div", "Date", "HomeTeam", "AwayTeam",
    "FTHG", "FTAG", "FTR",          # full-time goals + result
    "HS", "AS",                      # shots
    "HST", "AST",                    # shots on target
    "BFEH", "BFED", "BFEA",         # Betfair exchange odds (closing)
    "B365H", "B365D", "B365A",      # Bet365 as fallback
]


def _season_url(season_code: str) -> str:
    return f"{BASE_URL}/{season_code}/E0.csv"


def _download_season(season_code: str, retries: int = 3) -> pd.DataFrame:
    url = _season_url(season_code)
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            df = pd.read_csv(io.StringIO(response.text), encoding="latin-1")
            # keep only columns that exist in this season's CSV
            cols = [c for c in COLS_KEEP if c in df.columns]
            df = df[cols].copy()
            # parse date — football-data uses DD/MM/YY or DD/MM/YYYY
            df["Date"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")
            df = df.dropna(subset=["Date", "HomeTeam", "AwayTeam", "FTR"])
            year_start = int("20" + season_code[:2])
            df["season"] = f"{year_start}/{year_start + 1}"
            logger.info(f"  Downloaded {season_code}: {len(df)} matches")
            return df
        except Exception as exc:
            logger.warning(f"  Attempt {attempt + 1} failed for {season_code}: {exc}")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Failed to download season {season_code} after {retries} retries")


def download_all(
    seasons: list[str] | None = None,
    force: bool = False,
    force_current: bool = False,
) -> pd.DataFrame:
    """
    Download all seasons, cache to CSV, return combined DataFrame.

    Parameters
    ----------
    seasons : season codes to collect. Defaults to 2014/15 through the
        currently active season (July rollover).
    force : always re-download every season.
    force_current : only re-download the last (current) season — older season
        CSVs on football-data.co.uk are immutable, so caching them is fine, but
        the current-season file grows every weekend and must be refreshed for
        Elo / rolling form to stay live. Falls back to the cached copy if the
        network request fails, so a flaky connection can't break the pipeline.
        A brand-new season with no cache yet is skipped (Understat gap-fill
        covers those results) rather than aborting the pipeline.
    """
    if seasons is None:
        seasons = _all_seasons()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    current_season = seasons[-1] if seasons else None

    for season_code in seasons:
        cache_path = RAW_DIR / f"E0_{season_code}.csv"
        refresh = force or (force_current and season_code == current_season)
        needs_fetch = refresh or not cache_path.exists()

        if needs_fetch:
            try:
                logger.info(
                    f"  {'Refreshing' if refresh else 'Downloading'} season {season_code}..."
                )
                df = _download_season(season_code)
                df.to_csv(cache_path, index=False)
            except Exception as exc:
                if cache_path.exists():
                    logger.warning(
                        f"  Fetch failed for {season_code} ({exc}); "
                        f"using cached {cache_path.name}."
                    )
                    df = pd.read_csv(cache_path, parse_dates=["Date"])
                elif season_code == current_season:
                    logger.warning(
                        f"  Current season {season_code} not available yet ({exc}); skipping."
                    )
                    continue
                else:
                    raise
        else:
            logger.info(f"  Using cached {cache_path.name}")
            df = pd.read_csv(cache_path, parse_dates=["Date"])
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values("Date").reset_index(drop=True)
    logger.info(f"Total matches loaded: {len(combined)}")
    return combined


def ensure_season(year_start: int) -> pd.DataFrame:
    """Download/cache one season CSV (used for 2013/14 promotion base)."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    code = _season_code(year_start)
    cache_path = RAW_DIR / f"E0_{code}.csv"
    if cache_path.exists():
        return pd.read_csv(cache_path, parse_dates=["Date"])
    df = _download_season(code)
    df.to_csv(cache_path, index=False)
    return df


def load_cached() -> pd.DataFrame:
    """Load all cached season CSVs without re-downloading."""
    frames = []
    for path in sorted(RAW_DIR.glob("E0_*.csv")):
        code = path.stem.split("_")[-1]
        try:
            year_start = int("20" + code[:2])
        except ValueError:
            continue
        if year_start < FIRST_SEASON_START:
            continue
        frames.append(pd.read_csv(path, parse_dates=["Date"]))
    if not frames:
        raise FileNotFoundError(
            f"No cached data found in {RAW_DIR}. Run download_all() first."
        )
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values("Date").reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = download_all()
    print(df.head())
    print(f"\nShape: {df.shape}")
    print(f"Seasons: {df['season'].unique()}")
    print(f"Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
