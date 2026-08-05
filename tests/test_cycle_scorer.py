"""Tests for cycle_scorer: signal computation and 5-level scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nse_screener.cycle_scorer import (
    CYCLE_LABELS,
    _compute_rsi,
    _score_rsi,
    _score_sma_ratio,
    _score_week52_position,
    _score_vol_ratio,
    compute_signals,
    score_latest,
    score_stocks,
)


# ---------------------------------------------------------------------------
# Individual scoring functions
# ---------------------------------------------------------------------------


class TestScoreRsi:
    def test_healthy_range_scores_4(self):
        assert _score_rsi(55) == 4.0

    def test_boundary_45_scores_4(self):
        assert _score_rsi(45) == 4.0

    def test_boundary_65_scores_4(self):
        assert _score_rsi(65) == 4.0

    def test_oversold_scores_1(self):
        assert _score_rsi(20) == 1.0

    def test_overbought_scores_1(self):
        assert _score_rsi(85) == 1.0

    def test_nan_returns_neutral(self):
        assert _score_rsi(float("nan")) == 2.0


class TestScoreSmaRatio:
    def test_strongly_above_scores_4(self):
        assert _score_sma_ratio(1.15) == 4.0

    def test_just_above_scores_3(self):
        assert _score_sma_ratio(1.05) == 3.0

    def test_near_sma_scores_2(self):
        assert _score_sma_ratio(1.0) == 2.0

    def test_below_sma_scores_1(self):
        assert _score_sma_ratio(0.88) == 1.0

    def test_far_below_scores_0(self):
        assert _score_sma_ratio(0.80) == 0.0

    def test_nan_returns_neutral(self):
        assert _score_sma_ratio(float("nan")) == 2.0


class TestScoreWeek52Position:
    def test_sweet_spot_scores_4(self):
        assert _score_week52_position(0.45) == 4.0

    def test_near_high_scores_1(self):
        assert _score_week52_position(0.98) == 1.0

    def test_near_low_scores_1(self):
        assert _score_week52_position(0.05) == 1.0

    def test_nan_returns_neutral(self):
        assert _score_week52_position(float("nan")) == 2.0


class TestScoreVolRatio:
    def test_confirming_volume_scores_4(self):
        assert _score_vol_ratio(1.5) == 4.0

    def test_normal_volume_scores_3(self):
        assert _score_vol_ratio(0.95) == 3.0

    def test_low_volume_scores_1(self):
        assert _score_vol_ratio(0.3) == 1.0

    def test_nan_returns_neutral(self):
        assert _score_vol_ratio(float("nan")) == 2.0


# ---------------------------------------------------------------------------
# compute_signals
# ---------------------------------------------------------------------------


class TestComputeSignals:
    def test_adds_expected_columns(self, bull_df):
        out = compute_signals(bull_df)
        for col in ("rsi_14", "sma_50", "sma_150", "sma_200", "sma_200_slope",
                    "week52_high", "week52_low", "week52_position",
                    "vol_sma_50", "vol_ratio", "hist_high"):
            assert col in out.columns, f"Missing column: {col}"

    def test_row_count_preserved(self, bull_df):
        out = compute_signals(bull_df)
        assert len(out) == len(bull_df)

    def test_multi_ticker_row_count(self, multi_df):
        out = compute_signals(multi_df)
        assert len(out) == len(multi_df)

    def test_hist_high_never_decreases(self, bull_df):
        out = compute_signals(bull_df)
        bull = out[out["ticker"] == "BULL"].sort_values("date")
        assert (bull["hist_high"].diff().dropna() >= 0).all()

    def test_sma_200_slope_positive_for_uptrend(self, bull_df):
        out = compute_signals(bull_df)
        latest = out.sort_values("date").groupby("ticker").last()
        assert latest.loc["BULL", "sma_200_slope"] > 0

    def test_week52_position_in_unit_interval(self, bull_df):
        out = compute_signals(bull_df)
        pos = out["week52_position"].dropna()
        assert (pos >= 0).all() and (pos <= 1).all()

    def test_empty_df_returns_empty(self):
        empty = pd.DataFrame(
            columns=["date", "ticker", "exchange", "sector", "industry",
                     "sub_category", "market_cap_cr", "yf_symbol",
                     "open", "high", "low", "close", "adj_close", "volume"]
        )
        out = compute_signals(empty)
        assert out.empty

    def test_falls_back_to_close_when_adj_close_missing(self, bull_df):
        df = bull_df.drop(columns=["adj_close"])
        out = compute_signals(df, price_col="adj_close")
        assert "sma_200" in out.columns


# ---------------------------------------------------------------------------
# score_latest / score_stocks
# ---------------------------------------------------------------------------


class TestScoreLatest:
    def test_returns_one_row_per_ticker(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        assert len(scored) == multi_df["ticker"].nunique()

    def test_cycle_score_in_valid_range(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        assert scored["cycle_score"].between(1, 5).all()

    def test_cycle_label_matches_score(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        for _, row in scored.iterrows():
            assert row["cycle_label"] == CYCLE_LABELS[row["cycle_score"]]

    def test_uptrend_scores_higher_than_downtrend(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        signals = compute_signals(combined)
        scored = score_latest(signals).set_index("ticker")
        assert scored.loc["BULL", "cycle_score"] > scored.loc["BEAR", "cycle_score"]

    def test_empty_signals_returns_empty(self):
        empty = pd.DataFrame()
        out = score_latest(empty)
        assert out.empty

    def test_score_stocks_one_shot(self, bull_df):
        scored = score_stocks(bull_df)
        assert len(scored) == 1
        assert "cycle_score" in scored.columns
        assert "cycle_label" in scored.columns
