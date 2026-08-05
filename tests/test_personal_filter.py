"""Tests for personal screening criteria filter (5 criteria)."""

from __future__ import annotations

import pandas as pd
import pytest

from nse_screener.cycle_scorer import compute_signals, score_latest
from nse_screener.personal_filter import (
    PersonalFilterConfig,
    apply_personal_filter,
    filter_personal,
)


def _scored(df: pd.DataFrame) -> pd.DataFrame:
    return score_latest(compute_signals(df))


class TestPersonalFilterConfig:
    def test_defaults(self):
        cfg = PersonalFilterConfig()
        assert cfg.min_market_cap == 1_000.0
        assert cfg.near_52w_threshold == 0.90
        assert cfg.near_ath_threshold == 0.75
        assert cfg.min_vol_ratio == 1.0


class TestApplyPersonalFilter:
    def test_has_all_criteria_columns(self, bull_df):
        result = apply_personal_filter(_scored(bull_df))
        for i in range(1, 6):
            assert f"pf_c{i}" in result.columns
        assert "pf_pass" in result.columns
        assert "pf_criteria_met" in result.columns

    def test_bull_big_cap_passes_all(self, bull_df):
        scored = _scored(bull_df)
        result = apply_personal_filter(scored, PersonalFilterConfig(min_market_cap=1_000.0))
        row = result.iloc[0]
        assert bool(row["pf_pass"]) is True
        assert int(row["pf_criteria_met"]) == 5

    def test_p1_fails_for_small_cap(self, bull_df):
        bull_df = bull_df.copy()
        bull_df["market_cap_cr"] = 500.0
        result = apply_personal_filter(_scored(bull_df), PersonalFilterConfig(min_market_cap=1_000.0))
        assert bool(result.iloc[0]["pf_c1"]) is False

    def test_p2_fails_for_downtrend(self, bear_df):
        result = apply_personal_filter(_scored(bear_df))
        assert bool(result.iloc[0]["pf_c2"]) is False

    def test_p1_is_mcap_threshold(self, bull_df):
        scored = _scored(bull_df)
        actual_mcap = float(scored.iloc[0]["market_cap_cr"])
        # Set threshold just above actual → fails
        cfg_high = PersonalFilterConfig(min_market_cap=actual_mcap + 1.0)
        assert bool(apply_personal_filter(scored, cfg_high).iloc[0]["pf_c1"]) is False
        # Set threshold just below actual → passes
        cfg_low = PersonalFilterConfig(min_market_cap=actual_mcap - 1.0)
        assert bool(apply_personal_filter(scored, cfg_low).iloc[0]["pf_c1"]) is True

    def test_pf_criteria_met_equals_sum_of_booleans(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        scored = score_latest(compute_signals(combined))
        result = apply_personal_filter(scored)
        crit_cols = [f"pf_c{i}" for i in range(1, 6)]
        computed_sum = result[crit_cols].sum(axis=1)
        pd.testing.assert_series_equal(
            result["pf_criteria_met"].astype(int),
            computed_sum.astype(int),
            check_names=False,
        )

    def test_custom_thresholds_accepted(self, bull_df):
        cfg = PersonalFilterConfig(
            min_market_cap=100.0,
            near_52w_threshold=0.50,
            near_ath_threshold=0.50,
            min_vol_ratio=0.5,
        )
        result = apply_personal_filter(_scored(bull_df), cfg)
        assert "pf_pass" in result.columns


class TestFilterPersonal:
    def test_returns_only_passing(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        scored = score_latest(compute_signals(combined))
        result = apply_personal_filter(scored)
        passing = filter_personal(result)
        assert (passing["pf_pass"] == True).all()

    def test_raises_if_pf_pass_missing(self, bull_df):
        with pytest.raises(ValueError, match="pf_pass"):
            filter_personal(bull_df)
