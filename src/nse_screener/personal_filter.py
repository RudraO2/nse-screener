from __future__ import annotations

"""Personal screening criteria filter.

5 criteria — individually toggleable, all True = pf_pass.

  P1  market_cap_cr >= min_market_cap     (default 1000 cr)
  P2  upward trend: price > SMA(200) AND sma_200_slope > 0
  P3  near 52-week high: price >= week52_high * near_52w_threshold  (default 0.90)
  P4  near ATH: price >= hist_high * near_ath_threshold             (default 0.75)
  P5  volume rising: vol_ratio >= min_vol_ratio                      (default 1.0)

hist_high is the expanding-window maximum in the fetched price history.
For a true ATH signal use --period max when fetching prices.
"""

import pandas as pd
from dataclasses import dataclass


@dataclass
class PersonalFilterConfig:
    min_market_cap: float = 1_000.0      # crore
    near_52w_threshold: float = 0.90     # price >= 90% of 52w high
    near_ath_threshold: float = 0.75     # price >= 75% of hist high
    min_vol_ratio: float = 1.0           # current vol >= 1× 50d avg


def apply_personal_filter(
    latest: pd.DataFrame,
    config: PersonalFilterConfig | None = None,
    price_col: str = "adj_close",
) -> pd.DataFrame:
    """Evaluate personal criteria on one-row-per-ticker DataFrame.

    Args:
        latest: Output of score_latest() or apply_minervini() — one row per ticker.
                Requires columns: market_cap_cr, sma_200, sma_200_slope,
                week52_high, hist_high, vol_ratio, and price_col.
        config: Threshold configuration. Uses defaults if None.
        price_col: Price column (adj_close or close).

    Returns:
        Same DataFrame with added columns:
        pf_c1 … pf_c5 (bool per criterion), pf_pass (all True), pf_criteria_met (int).
    """
    if config is None:
        config = PersonalFilterConfig()

    if price_col not in latest.columns and "close" in latest.columns:
        price_col = "close"

    out = latest.copy()
    price = out[price_col]

    out["pf_c1"] = out["market_cap_cr"] >= config.min_market_cap
    out["pf_c2"] = (price > out["sma_200"]) & (out["sma_200_slope"] > 0)
    out["pf_c3"] = price >= out["week52_high"] * config.near_52w_threshold
    out["pf_c4"] = price >= out["hist_high"] * config.near_ath_threshold
    out["pf_c5"] = out["vol_ratio"] >= config.min_vol_ratio

    criteria_cols = [f"pf_c{i}" for i in range(1, 6)]
    out["pf_criteria_met"] = out[criteria_cols].sum(axis=1)
    out["pf_pass"] = out["pf_criteria_met"] == 5

    return out


def filter_personal(df: pd.DataFrame) -> pd.DataFrame:
    """Return only rows where pf_pass is True."""
    if "pf_pass" not in df.columns:
        raise ValueError("Run apply_personal_filter() first — 'pf_pass' column missing.")
    return df[df["pf_pass"]].copy()
