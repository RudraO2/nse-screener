"""Integration test: full screening pipeline end-to-end."""

from __future__ import annotations

import pandas as pd
import pytest

from nse_screener.cycle_scorer import compute_signals, score_latest
from nse_screener.minervini import apply_minervini, filter_minervini
from nse_screener.personal_filter import PersonalFilterConfig, apply_personal_filter, filter_personal
from nse_screener.ranker import format_top_n_table, rank_by_industry


class TestFullPipeline:
    def test_signals_to_score_to_rank(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        ranked = rank_by_industry(scored, top_n=3)

        assert not ranked.empty
        assert "cycle_score" in ranked.columns
        assert "industry_rank" in ranked.columns
        assert (ranked.groupby("rank_group")["industry_rank"].max() <= 3).all()

    def test_minervini_pipeline(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        signals = compute_signals(combined)
        mt_result = apply_minervini(signals)
        passing = filter_minervini(mt_result)

        assert "BULL" in passing["ticker"].values
        assert "BEAR" not in passing["ticker"].values

    def test_personal_pipeline(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        signals = compute_signals(combined)
        scored = score_latest(signals)
        pf_result = apply_personal_filter(scored, PersonalFilterConfig(min_market_cap=1_000.0))
        passing = filter_personal(pf_result)

        assert "BULL" in passing["ticker"].values
        assert "BEAR" not in passing["ticker"].values

    def test_combined_minervini_and_personal(self, bull_df, bear_df):
        combined = pd.concat([bull_df, bear_df], ignore_index=True)
        signals = compute_signals(combined)

        mt_result = apply_minervini(signals)
        cycle_scored = score_latest(signals)
        mt_result = mt_result.merge(
            cycle_scored[["ticker", "cycle_score", "cycle_label", "sma_200_ratio"]],
            on="ticker",
            how="left",
        )
        mt_passing = filter_minervini(mt_result)
        pf_result = apply_personal_filter(mt_passing, PersonalFilterConfig(min_market_cap=1_000.0))
        final = filter_personal(pf_result)

        assert "BULL" in final["ticker"].values

    def test_ranked_table_is_printable(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        ranked = rank_by_industry(scored, top_n=5)
        table = format_top_n_table(ranked)
        assert len(table) > 0
        assert "Finance" in table

    def test_pipeline_output_columns_superset(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        required = {"ticker", "sector", "industry", "cycle_score", "cycle_label"}
        assert required.issubset(set(scored.columns))

    def test_min_score_filter(self, multi_df):
        signals = compute_signals(multi_df)
        scored = score_latest(signals)
        filtered = scored[scored["cycle_score"] >= 4]
        ranked = rank_by_industry(filtered, top_n=10)
        if not ranked.empty:
            assert (ranked["cycle_score"] >= 4).all()
