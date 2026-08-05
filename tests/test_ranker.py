"""Tests for top-N ranker."""

from __future__ import annotations

import pandas as pd
import pytest

from nse_screener.cycle_scorer import compute_signals, score_latest
from nse_screener.ranker import format_top_n_table, rank_by_industry


def _scored(df: pd.DataFrame) -> pd.DataFrame:
    return score_latest(compute_signals(df))


class TestRankByIndustry:
    def test_returns_at_most_top_n_per_group(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=2)
        assert (ranked.groupby("rank_group")["industry_rank"].max() <= 2).all()

    def test_industry_rank_starts_at_1(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=10)
        assert (ranked.groupby("rank_group")["industry_rank"].min() == 1).all()

    def test_industry_rank_is_sequential(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=10)
        for _, grp in ranked.groupby("rank_group"):
            ranks = list(grp["industry_rank"])
            assert ranks == list(range(1, len(ranks) + 1))

    def test_best_cycle_score_ranks_first(self, multi_df):
        scored = _scored(multi_df)
        ranked = rank_by_industry(scored, top_n=10, group_col="sub_category")
        for _, grp in ranked.groupby("rank_group"):
            scores = list(grp["cycle_score"])
            assert scores == sorted(scores, reverse=True)

    def test_fallback_to_industry_when_sub_category_missing(self, multi_df):
        df = _scored(multi_df).drop(columns=["sub_category"])
        ranked = rank_by_industry(df, top_n=5, group_col="sub_category")
        assert "rank_group" in ranked.columns

    def test_all_tickers_present_when_top_n_exceeds_group_size(self, multi_df):
        scored = _scored(multi_df)
        ranked = rank_by_industry(scored, top_n=100)
        assert set(ranked["ticker"]) == set(scored["ticker"])

    def test_adds_rank_group_and_industry_rank_columns(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=3)
        assert "rank_group" in ranked.columns
        assert "industry_rank" in ranked.columns

    def test_empty_input_returns_empty(self):
        empty = pd.DataFrame(columns=["ticker", "sector", "industry",
                                       "sub_category", "cycle_score"])
        result = rank_by_industry(empty, top_n=10)
        assert result.empty


class TestFormatTopNTable:
    def test_returns_string(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=3)
        table = format_top_n_table(ranked)
        assert isinstance(table, str)

    def test_contains_ticker_names(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=3)
        table = format_top_n_table(ranked)
        for ticker in ["TCS", "HDFC"]:
            assert ticker in table

    def test_contains_sector_name(self, multi_df):
        ranked = rank_by_industry(_scored(multi_df), top_n=3)
        table = format_top_n_table(ranked)
        assert "Finance" in table
        assert "Technology Services" in table

    def test_empty_returns_no_stocks_message(self):
        result = format_top_n_table(pd.DataFrame())
        assert "No stocks" in result

    def test_shows_minervini_column_when_present(self, multi_df):
        scored = _scored(multi_df)
        scored["mt_criteria_met"] = 7
        ranked = rank_by_industry(scored, top_n=3)
        table = format_top_n_table(ranked)
        assert "MT=" in table
