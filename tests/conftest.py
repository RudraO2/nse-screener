"""Shared pytest fixtures — deterministic synthetic OHLCV data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_ohlcv(
    ticker: str,
    sector: str,
    industry: str,
    sub_category: str,
    drift: float,
    market_cap_cr: float,
    n_days: int = 400,
    vol_multiplier: float = 1.0,
    seed: int | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    noise = rng.normal(0, 0.003, n_days) if seed is not None else np.zeros(n_days)
    prices = 100.0 * np.exp(drift * t + np.cumsum(noise))
    volume = np.full(n_days, 2_000_000.0 * vol_multiplier)
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    return pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "exchange": "NSE",
            "sector": sector,
            "industry": industry,
            "sub_category": sub_category,
            "market_cap_cr": market_cap_cr,
            "yf_symbol": f"{ticker}.NS",
            "open": prices * 0.995,
            "high": prices * 1.005,
            "low": prices * 0.995,
            "close": prices,
            "adj_close": prices,
            "volume": volume,
        }
    )


@pytest.fixture()
def bull_df() -> pd.DataFrame:
    """Single strong uptrend stock. Passes Minervini + personal filter."""
    return _make_ohlcv("BULL", "Finance", "Banks", "Large Cap Banks", 0.00115, 5000.0)


@pytest.fixture()
def bear_df() -> pd.DataFrame:
    """Single downtrend stock. Fails most filters."""
    return _make_ohlcv("BEAR", "Finance", "Banks", "PSU Banks", -0.0004, 5000.0)


@pytest.fixture()
def multi_df() -> pd.DataFrame:
    """Multi-ticker, multi-sector, multi-industry DataFrame."""
    frames = [
        _make_ohlcv("HDFC",  "Finance",              "Banks",       "Large Cap Banks", 0.00115, 800_000.0),
        _make_ohlcv("ICICI", "Finance",              "Banks",       "Large Cap Banks", 0.00090, 600_000.0),
        _make_ohlcv("SBI",   "Finance",              "Banks",       "PSU Banks",       0.00070, 500_000.0),
        _make_ohlcv("PNB",   "Finance",              "Banks",       "PSU Banks",      -0.00020,  50_000.0),
        _make_ohlcv("TCS",   "Technology Services",  "IT Services", "IT Services",    0.00100, 1_200_000.0),
        _make_ohlcv("INFY",  "Technology Services",  "IT Services", "IT Services",    0.00080,   700_000.0),
        _make_ohlcv("WIPRO", "Technology Services",  "IT Services", "IT Services",    0.00040,   250_000.0),
    ]
    return pd.concat(frames, ignore_index=True)
