"""Tests for data_fetcher cache logic (no network calls)."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

from nse_screener.data_fetcher import cache_age_hours, get_or_refresh_prices, save_price_history


class TestCacheAgeHours:
    def test_returns_none_for_missing_file(self, tmp_path):
        assert cache_age_hours(tmp_path / "nonexistent.csv") is None

    def test_returns_float_for_existing_file(self, tmp_path):
        p = tmp_path / "test.csv"
        p.write_text("a,b\n1,2\n")
        age = cache_age_hours(p)
        assert isinstance(age, float)
        assert age >= 0

    def test_fresh_file_has_small_age(self, tmp_path):
        p = tmp_path / "fresh.csv"
        p.write_text("x\n")
        age = cache_age_hours(p)
        assert age < 0.01  # less than 36 seconds old


class TestSavePriceHistory:
    def test_creates_parent_dirs(self, tmp_path):
        out = tmp_path / "nested" / "dir" / "prices.csv"
        df = pd.DataFrame({"a": [1, 2]})
        save_price_history(df, out)
        assert out.exists()

    def test_csv_is_readable(self, tmp_path):
        out = tmp_path / "prices.csv"
        df = pd.DataFrame({"ticker": ["TCS"], "close": [3000.0]})
        save_price_history(df, out)
        loaded = pd.read_csv(out)
        assert list(loaded["ticker"]) == ["TCS"]


class TestGetOrRefreshPrices:
    def _make_cache(self, tmp_path: Path) -> Path:
        cache = tmp_path / "prices.csv"
        df = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=3, freq="B"),
            "ticker": "TEST",
            "exchange": "NSE",
            "sector": "Finance",
            "industry": "Banks",
            "sub_category": "Banks",
            "market_cap_cr": 1000.0,
            "yf_symbol": "TEST.NS",
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "adj_close": [100.5, 101.5, 102.5],
            "volume": [1_000_000.0] * 3,
        })
        save_price_history(df, cache)
        return cache

    def test_fresh_cache_not_refreshed(self, tmp_path):
        cache = self._make_cache(tmp_path)
        df, was_refreshed = get_or_refresh_prices(
            cache_path=cache,
            max_age_hours=24,
            force_refresh=False,
        )
        assert not was_refreshed
        assert not df.empty

    def test_force_refresh_ignores_fresh_cache(self, tmp_path, monkeypatch):
        cache = self._make_cache(tmp_path)
        fresh_data = pd.DataFrame({"ticker": ["FRESH"], "close": [999.0]})

        monkeypatch.setattr(
            "nse_screener.data_fetcher.fetch_stocks_from_mapping",
            lambda **_: fresh_data,
        )
        df, was_refreshed = get_or_refresh_prices(
            cache_path=cache,
            max_age_hours=24,
            force_refresh=True,
        )
        assert was_refreshed

    def test_stale_cache_triggers_refresh(self, tmp_path, monkeypatch):
        cache = self._make_cache(tmp_path)
        fresh_data = pd.DataFrame({"ticker": ["NEW"], "close": [500.0]})

        monkeypatch.setattr(
            "nse_screener.data_fetcher.fetch_stocks_from_mapping",
            lambda **_: fresh_data,
        )
        # max_age_hours=0 makes any cache instantly stale
        df, was_refreshed = get_or_refresh_prices(
            cache_path=cache,
            max_age_hours=0,
            force_refresh=False,
        )
        assert was_refreshed

    def test_missing_cache_triggers_refresh(self, tmp_path, monkeypatch):
        fresh_data = pd.DataFrame({"ticker": ["NEW"], "close": [500.0]})
        monkeypatch.setattr(
            "nse_screener.data_fetcher.fetch_stocks_from_mapping",
            lambda **_: fresh_data,
        )
        df, was_refreshed = get_or_refresh_prices(
            cache_path=tmp_path / "nonexistent.csv",
            max_age_hours=24,
        )
        assert was_refreshed

    def test_tickers_filter_bypasses_cache(self, tmp_path, monkeypatch):
        cache = self._make_cache(tmp_path)
        fresh_data = pd.DataFrame({"ticker": ["RELIANCE"], "close": [2800.0]})
        monkeypatch.setattr(
            "nse_screener.data_fetcher.fetch_stocks_from_mapping",
            lambda **_: fresh_data,
        )
        df, was_refreshed = get_or_refresh_prices(
            cache_path=cache,
            max_age_hours=24,
            tickers=["RELIANCE"],
        )
        assert was_refreshed

    def test_returns_tuple(self, tmp_path):
        cache = self._make_cache(tmp_path)
        result = get_or_refresh_prices(cache_path=cache, max_age_hours=24)
        assert isinstance(result, tuple)
        assert len(result) == 2
