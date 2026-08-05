from __future__ import annotations

"""Howard Marks market cycle scoring for individual stocks.

5-level output: Very Good / Good / Moderate / Fair / Bad

Signals (all computed from OHLCV, no external data):
  - RSI(14)              momentum
  - Price / SMA(200)     trend position
  - 52-week range %      where in annual cycle
  - Volume / SMA(50)     institutional confirmation

Howard Marks insight: best entry = recovering from lows, not at peak.
So 52-week position sweet spot is 25-65%, not 85-100%.
"""

import numpy as np
import pandas as pd

CYCLE_LABELS: dict[int, str] = {
    5: "Very Good",
    4: "Good",
    3: "Moderate",
    2: "Fair",
    1: "Bad",
}

_SIGNAL_WEIGHTS = {
    "sma": 0.35,
    "rsi": 0.25,
    "w52": 0.25,
    "vol": 0.15,
}


# ---------------------------------------------------------------------------
# Technical indicator helpers
# ---------------------------------------------------------------------------


def _rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=max(window // 2, 1)).mean()


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


# ---------------------------------------------------------------------------
# Per-signal scoring (each returns 0.0–4.0)
# ---------------------------------------------------------------------------


def _score_sma_ratio(ratio: float) -> float:
    """Price / SMA200. Strong uptrend = high score."""
    if pd.isna(ratio):
        return 2.0
    if ratio >= 1.10:
        return 4.0
    if ratio >= 1.02:
        return 3.0
    if ratio >= 0.95:
        return 2.0
    if ratio >= 0.85:
        return 1.0
    return 0.0


def _score_rsi(rsi: float) -> float:
    """RSI(14). Best in 45-65: healthy momentum, not overbought/oversold."""
    if pd.isna(rsi):
        return 2.0
    if 45 <= rsi <= 65:
        return 4.0
    if 35 <= rsi < 45 or 65 < rsi <= 72:
        return 3.0
    if 25 <= rsi < 35 or 72 < rsi <= 80:
        return 2.0
    return 1.0  # <25 (deep oversold) or >80 (exhaustion)


def _score_week52_position(pos: float) -> float:
    """Position in 52-week high/low range.

    0 = at 52w low, 1 = at 52w high.
    Sweet spot = 25-65%: recovering but not extended (early-to-mid cycle).
    """
    if pd.isna(pos):
        return 2.0
    if 0.25 <= pos <= 0.65:
        return 4.0
    if 0.65 < pos <= 0.80 or 0.15 <= pos < 0.25:
        return 3.0
    if 0.80 < pos <= 0.95:
        return 2.0
    if pos > 0.95:
        return 1.0  # near 52w high = late cycle / extended
    return 1.0  # <0.15 = near 52w low (still falling or very early)


def _score_vol_ratio(ratio: float) -> float:
    """Volume vs 50-day average. 1.1-2.5× = institutional participation."""
    if pd.isna(ratio):
        return 2.0
    if 1.1 <= ratio <= 2.5:
        return 4.0
    if 0.8 <= ratio < 1.1 or ratio > 2.5:
        return 3.0  # normal or potential climax volume
    if 0.5 <= ratio < 0.8:
        return 2.0
    return 1.0  # <0.5 = drying up


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------


def compute_signals(df: pd.DataFrame, price_col: str = "adj_close") -> pd.DataFrame:
    """Compute per-ticker technical signals.

    Args:
        df: Enriched OHLCV DataFrame from data_fetcher with columns
            [date, ticker, open, high, low, close, adj_close, volume].
            May contain multiple tickers; must be sortable by ticker+date.
        price_col: Column to use as price series for indicator computation.

    Returns:
        Same rows as input with added signal columns:
        rsi_14, sma_50, sma_150, sma_200, sma_200_slope,
        week52_high, week52_low, week52_position, vol_sma_50, vol_ratio.
    """
    if price_col not in df.columns and "close" in df.columns:
        price_col = "close"

    frames: list[pd.DataFrame] = []
    for _ticker, grp in df.groupby("ticker", sort=False):
        grp = grp.sort_values("date").copy()
        price = grp[price_col]
        volume = grp["volume"]

        grp["rsi_14"] = _compute_rsi(price, 14)
        grp["sma_50"] = _rolling_mean(price, 50)
        grp["sma_150"] = _rolling_mean(price, 150)
        grp["sma_200"] = _rolling_mean(price, 200)
        # Slope proxy: SMA200 today vs 20 trading days ago (1 calendar month)
        grp["sma_200_slope"] = grp["sma_200"] - grp["sma_200"].shift(20)

        rolling_252 = price.rolling(window=252, min_periods=60)
        grp["week52_high"] = rolling_252.max()
        grp["week52_low"] = rolling_252.min()
        spread = (grp["week52_high"] - grp["week52_low"]).replace(0, np.nan)
        grp["week52_position"] = (price - grp["week52_low"]) / spread

        grp["vol_sma_50"] = _rolling_mean(volume, 50)
        grp["vol_ratio"] = volume / grp["vol_sma_50"].replace(0, np.nan)
        # Expanding max = ATH proxy within the available data window
        grp["hist_high"] = price.expanding().max()

        frames.append(grp)

    if not frames:
        return df.copy()
    return pd.concat(frames, ignore_index=True)


def score_latest(signals: pd.DataFrame, price_col: str = "adj_close") -> pd.DataFrame:
    """Score cycle position using latest available row per ticker.

    Args:
        signals: Output of compute_signals().
        price_col: Price column used for SMA ratio.

    Returns:
        One row per ticker with all signal columns plus:
        sma_200_ratio, cycle_score (1-5), cycle_label.
    """
    if signals.empty:
        return pd.DataFrame()

    if price_col not in signals.columns and "close" in signals.columns:
        price_col = "close"

    latest = signals.sort_values("date").groupby("ticker").last().reset_index()
    latest["sma_200_ratio"] = latest[price_col] / latest["sma_200"].replace(0, np.nan)

    s_sma = latest["sma_200_ratio"].map(_score_sma_ratio)
    s_rsi = latest["rsi_14"].map(_score_rsi)
    s_w52 = latest["week52_position"].map(_score_week52_position)
    s_vol = latest["vol_ratio"].map(_score_vol_ratio)

    composite = (
        _SIGNAL_WEIGHTS["sma"] * s_sma
        + _SIGNAL_WEIGHTS["rsi"] * s_rsi
        + _SIGNAL_WEIGHTS["w52"] * s_w52
        + _SIGNAL_WEIGHTS["vol"] * s_vol
    )

    def _to_level(v: float) -> int:
        if v >= 3.25:
            return 5
        if v >= 2.5:
            return 4
        if v >= 1.75:
            return 3
        if v >= 1.0:
            return 2
        return 1

    latest["cycle_score"] = composite.map(_to_level)
    latest["cycle_label"] = latest["cycle_score"].map(CYCLE_LABELS)

    return latest


def score_stocks(
    df: pd.DataFrame,
    price_col: str = "adj_close",
) -> pd.DataFrame:
    """One-shot: compute signals then score. Returns one row per ticker."""
    signals = compute_signals(df, price_col=price_col)
    return score_latest(signals, price_col=price_col)
