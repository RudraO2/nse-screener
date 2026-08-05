from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .data_fetcher import (
    DEFAULT_CACHE_MAX_AGE_HOURS,
    DEFAULT_OUTPUT_PATH,
    cache_age_hours,
    fetch_stocks_from_mapping,
    get_or_refresh_prices,
    save_price_history,
)
from .mapping import DEFAULT_MAPPING_PATH, load_ticker_mapping

DEFAULT_SCORES_PATH = Path("data/scores/cycle_scores.csv")


# ---------------------------------------------------------------------------
# score subcommand  (the main / only command users need)
# ---------------------------------------------------------------------------


def _add_score_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mapping",
        default=str(DEFAULT_MAPPING_PATH),
        help="Path to ticker mapping CSV (stock list).",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        metavar="TICKER",
        help="Limit to specific tickers, e.g. RELIANCE TCS INFY. Skips cache.",
    )
    parser.add_argument(
        "--period",
        default="1y",
        help="History window for price data: 6mo, 1y, 2y, max (default 1y).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        default=False,
        help="Force re-download even if cached data is still fresh.",
    )
    parser.add_argument(
        "--cache-hours",
        type=float,
        default=DEFAULT_CACHE_MAX_AGE_HOURS,
        metavar="H",
        help=f"Re-fetch when cache is older than H hours (default {DEFAULT_CACHE_MAX_AGE_HOURS}).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_SCORES_PATH),
        help="Where to save the scored stocks CSV.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=1,
        choices=[1, 2, 3, 4, 5],
        help="Only show stocks with cycle_score >= this value (5=Very Good, 1=Bad).",
    )
    parser.add_argument(
        "--sector",
        default=None,
        help="Filter to one TradingView sector, e.g. Finance, 'Technology Services'.",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=20,
        help="Rows to print to console when not using --top-n (0 = all).",
    )
    parser.add_argument(
        "--minervini",
        action="store_true",
        default=False,
        help="Apply Minervini Trend Template filter (all 8 criteria must pass).",
    )
    parser.add_argument(
        "--personal",
        action="store_true",
        default=False,
        help="Apply personal criteria: market cap, trend, 52w high, ATH, volume.",
    )
    parser.add_argument(
        "--min-market-cap",
        type=float,
        default=1_000.0,
        metavar="CR",
        help="P1: minimum market cap in crore (default 1000).",
    )
    parser.add_argument(
        "--near-52w",
        type=float,
        default=0.90,
        metavar="FRAC",
        help="P3: price >= FRAC x 52w high (default 0.90 = within 10%%).",
    )
    parser.add_argument(
        "--near-ath",
        type=float,
        default=0.75,
        metavar="FRAC",
        help="P4: price >= FRAC x hist high (default 0.75). Use --period max for true ATH.",
    )
    parser.add_argument(
        "--min-vol-ratio",
        type=float,
        default=1.0,
        metavar="RATIO",
        help="P5: volume / 50d-avg >= RATIO (default 1.0).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        metavar="N",
        help="Top-N stocks per industry sub-category (default 10, 0 = flat list).",
    )
    parser.add_argument(
        "--top-n-output",
        default="data/output/top_n_by_industry.csv",
        help="CSV path for top-N ranked output.",
    )


def _cmd_score(args: argparse.Namespace) -> None:
    import pandas as pd

    from .cycle_scorer import compute_signals, score_latest
    from .minervini import apply_minervini, filter_minervini
    from .personal_filter import PersonalFilterConfig, apply_personal_filter, filter_personal

    # ── 1. Get prices (from cache or Yahoo Finance) ──────────────────────────
    age = cache_age_hours(DEFAULT_OUTPUT_PATH)
    if age is not None and not args.refresh and not args.tickers:
        print(f"Using cached prices ({age:.1f}h old). Use --refresh to force update.")
    else:
        action = "Refreshing" if args.refresh else "Fetching"
        scope = f"{len(args.tickers)} tickers" if args.tickers else "full universe (~4300 stocks)"
        print(f"{action} live price data from Yahoo Finance for {scope}...")
        print("This may take several minutes for the full universe.")

    prices, was_refreshed = get_or_refresh_prices(
        mapping_path=args.mapping,
        cache_path=DEFAULT_OUTPUT_PATH,
        max_age_hours=args.cache_hours,
        tickers=args.tickers,
        period=args.period,
        force_refresh=args.refresh,
    )

    if prices.empty:
        print("No price data returned. Check network or ticker names.")
        sys.exit(1)

    if was_refreshed:
        unique = prices["ticker"].nunique()
        print(f"Downloaded {len(prices)} rows for {unique} stocks.")
    else:
        print(f"Loaded {prices['ticker'].nunique()} stocks from cache.")

    # ── 2. Compute signals ───────────────────────────────────────────────────
    print("Computing signals (RSI, SMA, 52w range, volume)...")
    signals = compute_signals(prices)

    # ── 3. Score / filter ────────────────────────────────────────────────────
    if args.minervini:
        print("Applying Minervini Trend Template (8 criteria)...")
        scored = apply_minervini(signals)
        cycle_scored = score_latest(signals)
        scored = scored.merge(
            cycle_scored[["ticker", "cycle_score", "cycle_label", "sma_200_ratio"]],
            on="ticker",
            how="left",
        )
        scored = filter_minervini(scored)
        print(f"  {len(scored)} stocks pass all 8 criteria.")
    else:
        scored = score_latest(signals)

    if args.personal:
        pf_config = PersonalFilterConfig(
            min_market_cap=args.min_market_cap,
            near_52w_threshold=args.near_52w,
            near_ath_threshold=args.near_ath,
            min_vol_ratio=args.min_vol_ratio,
        )
        scored = apply_personal_filter(scored, config=pf_config)
        scored = filter_personal(scored)
        print(f"  {len(scored)} stocks pass personal criteria.")

    if args.sector:
        scored = scored[scored["sector"].str.casefold() == args.sector.casefold()]

    scored = scored[scored["cycle_score"] >= args.min_score]
    scored = scored.sort_values(["cycle_score", "sector", "industry"], ascending=[False, True, True])

    # ── 4. Save flat scores CSV ──────────────────────────────────────────────
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    base_cols = ["ticker", "sector", "industry", "cycle_score", "cycle_label",
                 "rsi_14", "sma_200_ratio", "week52_position", "vol_ratio", "market_cap_cr"]
    extra_cols: list[str] = []
    if args.minervini:
        extra_cols += ["mt_criteria_met", "rs_rank"]
    if args.personal:
        extra_cols += ["pf_criteria_met"]
    display_cols = base_cols[:5] + extra_cols + base_cols[5:]
    available = [c for c in display_cols if c in scored.columns]
    scored[available].to_csv(out, index=False)
    print(f"Saved {len(scored)} scored stocks -> {out}")

    # ── 5. Rank and display ──────────────────────────────────────────────────
    if args.top_n > 0:
        from .ranker import format_top_n_table, rank_by_industry, save_top_n

        ranked = rank_by_industry(scored, top_n=args.top_n)
        ranked_path = save_top_n(ranked, args.top_n_output)
        print(f"Saved top-{args.top_n} per industry -> {ranked_path}")
        print(format_top_n_table(ranked))
    else:
        n = len(scored) if args.show == 0 else args.show
        print()
        with pd.option_context("display.max_columns", 12, "display.width", 120,
                               "display.float_format", "{:.2f}".format):
            print(scored[available].head(n).to_string(index=False))


# ---------------------------------------------------------------------------
# mapping subcommand
# ---------------------------------------------------------------------------


def _add_mapping_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING_PATH))


def _cmd_mapping(args: argparse.Namespace) -> None:
    from .mapping import format_summary, summarize_mapping

    mapping = load_ticker_mapping(args.mapping)
    print(format_summary(summarize_mapping(mapping)))


# ---------------------------------------------------------------------------
# refresh subcommand  (power user: force full re-download)
# ---------------------------------------------------------------------------


def _add_refresh_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING_PATH))
    parser.add_argument("--period", default="1y")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH))


def _cmd_refresh(args: argparse.Namespace) -> None:
    print("Force-downloading fresh price data for full universe...")
    data = fetch_stocks_from_mapping(
        mapping_path=args.mapping,
        period=args.period,
    )
    out = save_price_history(data, args.output)
    print(f"Saved {len(data)} rows for {data['ticker'].nunique()} stocks -> {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.nse_screener",
        description="NSE/BSE stock screener — real-time data, Howard Marks cycle scoring.",
    )
    sub = parser.add_subparsers(dest="command")

    _add_score_args(sub.add_parser(
        "score",
        help="Screen stocks. Auto-fetches fresh data; uses cache when recent.",
    ))
    _add_mapping_args(sub.add_parser(
        "mapping",
        help="Validate and summarise the stock directory.",
    ))
    _add_refresh_args(sub.add_parser(
        "refresh",
        help="Force re-download of price data for the full universe.",
    ))

    args = parser.parse_args()

    if args.command == "score":
        _cmd_score(args)
    elif args.command == "mapping":
        _cmd_mapping(args)
    elif args.command == "refresh":
        _cmd_refresh(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
