from __future__ import annotations

"""Top-N ranking per industry/sub-category.

Sort key (descending priority):
  1. cycle_score         (1-5)
  2. mt_criteria_met     (0-8, if Minervini was applied)
  3. pf_criteria_met     (0-5, if personal filter was applied)
  4. week52_position     (0-1, higher = stronger price position)
  5. market_cap_cr       (liquidity tiebreaker)
"""

import textwrap

import pandas as pd

_SORT_COLS = [
    ("cycle_score",      False),
    ("mt_criteria_met",  False),
    ("pf_criteria_met",  False),
    ("week52_position",  False),
    ("market_cap_cr",    False),
]


def _build_sort_key(df: pd.DataFrame) -> tuple[list[str], list[bool]]:
    pairs = [(c, a) for c, a in _SORT_COLS if c in df.columns]
    if not pairs:
        return [], []
    cols, ascending = zip(*pairs)
    return list(cols), list(ascending)


def rank_by_industry(
    scored: pd.DataFrame,
    top_n: int = 10,
    group_col: str = "sub_category",
) -> pd.DataFrame:
    """Rank stocks within each industry group, return top-N per group.

    Args:
        scored: One row per ticker with at minimum: ticker, sector,
                industry, sub_category, cycle_score, cycle_label.
        top_n:  Number of stocks to keep per group.
        group_col: Column to group by. Defaults to 'sub_category';
                   fall back to 'industry' if not present.

    Returns:
        DataFrame sorted by group → rank, with added columns:
        rank_group (the group label), industry_rank (1-based within group).
    """
    if group_col not in scored.columns:
        group_col = "industry"

    sort_cols, ascending = _build_sort_key(scored)

    ranked_frames: list[pd.DataFrame] = []
    for group_label, grp in scored.groupby(group_col, sort=True):
        grp_sorted = grp.sort_values(sort_cols, ascending=ascending)
        if top_n > 0:
            grp_sorted = grp_sorted.head(top_n)
        grp_sorted = grp_sorted.copy()
        grp_sorted["rank_group"] = group_label
        grp_sorted["industry_rank"] = range(1, len(grp_sorted) + 1)
        ranked_frames.append(grp_sorted)

    if not ranked_frames:
        return pd.DataFrame()

    result = pd.concat(ranked_frames, ignore_index=True)
    return result.sort_values(["rank_group", "industry_rank"]).reset_index(drop=True)


def format_top_n_table(ranked: pd.DataFrame, top_n: int = 10) -> str:
    """Format ranked DataFrame as a human-readable grouped table."""
    if ranked.empty:
        return "No stocks to display."

    lines: list[str] = []
    group_col = "rank_group" if "rank_group" in ranked.columns else "sub_category"

    # Determine which optional columns are available
    has_mt = "mt_criteria_met" in ranked.columns
    has_pf = "pf_criteria_met" in ranked.columns

    for group_label, grp in ranked.groupby(group_col, sort=False):
        sector = grp["sector"].iloc[0] if "sector" in grp.columns else ""
        header = f"{'-'*60}"
        title = f"  {sector} > {group_label}" if sector else f"  {group_label}"
        lines.extend(["", header, title, header])

        for _, row in grp.iterrows():
            rank = int(row["industry_rank"]) if "industry_rank" in row.index else "-"
            ticker = str(row["ticker"])
            label = str(row.get("cycle_label", ""))
            score = int(row.get("cycle_score", 0))

            rsi = row.get("rsi_14", float("nan"))
            w52 = row.get("week52_position", float("nan"))
            vol = row.get("vol_ratio", float("nan"))
            mcap = row.get("market_cap_cr", float("nan"))

            rsi_str = f"RSI={rsi:.0f}" if pd.notna(rsi) else "RSI=?"
            w52_str = f"52w={w52:.0%}" if pd.notna(w52) else "52w=?"
            vol_str = f"Vol={vol:.1f}x" if pd.notna(vol) else "Vol=?"
            mcap_str = f"MCap={mcap:,.0f}cr" if pd.notna(mcap) else "MCap=?"

            extras = ""
            if has_mt and "mt_criteria_met" in row.index and pd.notna(row["mt_criteria_met"]):
                extras += f"  MT={int(row['mt_criteria_met'])}/8"
            if has_pf and "pf_criteria_met" in row.index and pd.notna(row["pf_criteria_met"]):
                extras += f"  PF={int(row['pf_criteria_met'])}/5"

            line = (
                f"  {rank:>2}. {ticker:<12} {label:<12} [{score}]"
                f"  {rsi_str}  {w52_str}  {vol_str}  {mcap_str}{extras}"
            )
            lines.append(line)

    lines.append("")
    return "\n".join(lines)


def save_top_n(ranked: pd.DataFrame, output_path: str | "Path") -> "Path":
    from pathlib import Path

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ranked.to_csv(out, index=False)
    return out
