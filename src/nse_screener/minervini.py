from __future__ import annotations

"""Mark Minervini Trend Template filter.

All 8 criteria must pass for a stock to qualify (mt_pass=True).

Criteria:
  C1  price > sma_150 AND price > sma_200
  C2  sma_150 > sma_200
  C3  sma_200 trending up (sma_200_slope > 0, i.e. rising vs 20 trading days ago)
  C4  sma_50 > sma_150 AND sma_50 > sma_200
  C5  price > sma_50
  C6  price >= 1.30 × week52_low  (at least 30% above 52-week low)
  C7  price <= 1.25 × week52_high (within 25% of 52-week high)
  C8  rs_rank >= 70  (top 30% of 12-month returns in universe)

Reference: Minervini, "Trade Like a Stock Market Wizard" (2013).
"""

import pandas as pd


_RS_LOOKBACK = 252  # trading days for relative strength calculation


def compute_rs_rank(latest: pd.DataFrame, price_col: str = "adj_close") -> pd.Series:
    """Percentile rank (0-100) of 12-month return within the universe.

    Args:
        latest: One row per ticker with columns including the price_col
                and a 'return_12m' column (added here if missing).
        price_col: Not used if 'return_12m' already present; kept for parity.

    Returns:
        Series of float (0-100) indexed like latest, named 'rs_rank'.
    """
    if "return_12m" not in latest.columns:
        raise ValueError(
            "latest must contain 'return_12m'. Call apply_minervini() which adds it."
        )
    return latest["return_12m"].rank(pct=True) * 100


def apply_minervini(
    signals: pd.DataFrame,
    price_col: str = "adj_close",
) -> pd.DataFrame:
    """Evaluate Minervini Trend Template on latest-row-per-ticker signals.

    Args:
        signals: Output of cycle_scorer.compute_signals() — one or more rows
                 per ticker sorted by date. Requires columns:
                 sma_50, sma_150, sma_200, sma_200_slope,
                 week52_high, week52_low, and the price_col.
        price_col: Price column (adj_close or close).

    Returns:
        One row per ticker (latest date) with added columns:
        return_12m, rs_rank,
        mt_c1 … mt_c8  (bool per criterion),
        mt_pass         (True if all 8 pass),
        mt_criteria_met (int 0-8, count of passing criteria).
    """
    if price_col not in signals.columns and "close" in signals.columns:
        price_col = "close"

    # Compute 12-month return per ticker before taking latest row
    if signals.empty:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for _ticker, grp in signals.groupby("ticker", sort=False):
        grp = grp.sort_values("date").copy()
        price = grp[price_col]
        price_12m_ago = price.shift(_RS_LOOKBACK)
        grp["return_12m"] = (price - price_12m_ago) / price_12m_ago.replace(0, float("nan"))
        frames.append(grp)

    with_returns = pd.concat(frames, ignore_index=True)
    latest = with_returns.sort_values("date").groupby("ticker").last().reset_index()

    # RS rank across universe
    latest["rs_rank"] = compute_rs_rank(latest, price_col)

    price = latest[price_col]

    latest["mt_c1"] = (price > latest["sma_150"]) & (price > latest["sma_200"])
    latest["mt_c2"] = latest["sma_150"] > latest["sma_200"]
    latest["mt_c3"] = latest["sma_200_slope"] > 0
    latest["mt_c4"] = (latest["sma_50"] > latest["sma_150"]) & (latest["sma_50"] > latest["sma_200"])
    latest["mt_c5"] = price > latest["sma_50"]
    latest["mt_c6"] = price >= latest["week52_low"] * 1.30
    latest["mt_c7"] = price <= latest["week52_high"] * 1.25
    latest["mt_c8"] = latest["rs_rank"] >= 70

    criteria_cols = [f"mt_c{i}" for i in range(1, 9)]
    latest["mt_criteria_met"] = latest[criteria_cols].sum(axis=1)
    latest["mt_pass"] = latest["mt_criteria_met"] == 8

    return latest


def filter_minervini(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows where mt_pass is True."""
    if "mt_pass" not in df.columns:
        raise ValueError("Run apply_minervini() first — 'mt_pass' column missing.")
    return df[df["mt_pass"]].copy()
