"""Tests for Minervini Trend Template (8 criteria)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nse_screener.cycle_scorer import compute_signals
from nse_screener.minervini import apply_minervini, compute_rs_rank, filter_minervini


class TestApplyMinervini:
    def test_returns_one_row_per_ticker(self, multi_df):
        signals = compute_signals(multi_df)
        result = apply_minervini(signals)
        assert len(result) == multi_df["ticker"].nunique()

    def test_has_all_criteria_columns(self, bull_df):
        signals = compute_signals(bull_df)
        result = apply_minervini(signals)
        for i in range(1, 9):
            assert f"mt_c{i}" in result.columns
        assert "mt_pass" in result.columns
        assert "mt_criteria_met" in result.columns
        assert "rs_rank" in result.columns

    def test_bull_passes_all_8(self, bull_df):
        signals = compute_signals(bull_df)
        result = apply_minervini(signals)
        row = result.iloc[0]
        assert row["mt_pass"] is True or row["mt_pass"] == True
        assert int(row["mt_criteria_met"]) == 8

    def test_bear_fails_most_criteria(self, bear_df):
        signals = compute_signals(bear_df)
        result = apply_minervini(signals)
        row = result.iloc[0]
        assert row["mt_pass"] is False or row["mt_pass"] == False
        assert int(row["mt_criteria_met"]) <= 3

    def test_uptrend_beats_downtrend_on_criteria_count(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        signals = compute_signals(combined)
        result = apply_minervini(signals).set_index("ticker")
        assert result.loc["BULL", "mt_criteria_met"] > result.loc["BEAR", "mt_criteria_met"]

    def test_rs_rank_in_0_100_range(self, multi_df):
        signals = compute_signals(multi_df)
        result = apply_minervini(signals)
        assert result["rs_rank"].between(0, 100).all()

    def test_mt_criteria_met_equals_sum_of_booleans(self, multi_df):
        signals = compute_signals(multi_df)
        result = apply_minervini(signals)
        crit_cols = [f"mt_c{i}" for i in range(1, 9)]
        computed_sum = result[crit_cols].sum(axis=1)
        pd.testing.assert_series_equal(
            result["mt_criteria_met"].astype(int),
            computed_sum.astype(int),
            check_names=False,
        )

    def test_c6_price_above_52w_low_by_30pct(self, bull_df):
        signals = compute_signals(bull_df)
        result = apply_minervini(signals)
        row = result.iloc[0]
        assert bool(row["mt_c6"]) is True

    def test_c3_sma200_trending_up_for_uptrend(self, bull_df):
        signals = compute_signals(bull_df)
        result = apply_minervini(signals)
        assert bool(result.iloc[0]["mt_c3"]) is True


class TestFilterMinervini:
    def test_returns_only_passing_rows(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        signals = compute_signals(combined)
        result = apply_minervini(signals)
        passing = filter_minervini(result)
        assert (passing["mt_pass"] == True).all()
        assert "BULL" in passing["ticker"].values

    def test_raises_if_mt_pass_missing(self, bull_df):
        with pytest.raises(ValueError, match="mt_pass"):
            filter_minervini(bull_df)

    def test_empty_when_all_fail(self, bear_df):
        signals = compute_signals(bear_df)
        result = apply_minervini(signals)
        passing = filter_minervini(result)
        assert passing.empty


class TestComputeRsRank:
    def test_raises_without_return_12m(self, bull_df):
        with pytest.raises(ValueError, match="return_12m"):
            compute_rs_rank(bull_df)
