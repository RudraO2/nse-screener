from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import yfinance as yf

try:
    from .mapping import DEFAULT_MAPPING_PATH, load_ticker_mapping
except ImportError:  # pragma: no cover - direct script execution fallback
    from mapping import DEFAULT_MAPPING_PATH, load_ticker_mapping


DEFAULT_OUTPUT_PATH = Path("data/raw/price_history.csv")
DEFAULT_CACHE_MAX_AGE_HOURS = 24
ENRICHED_OUTPUT_COLUMNS = [
    "date",
    "ticker",
    "exchange",
    "sector",
    "yf_symbol",
    "industry",
    "sub_category",
    "market_cap_cr",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
]


def fetch_price_history(
    symbols: Iterable[str],
    period: str = "1y",
    interval: str = "1d",
    auto_adjust: bool = False,
    progress: bool = False,
) -> pd.DataFrame:
    """Download OHLCV data from Yahoo Finance for one or more NSE/BSE symbols."""
    symbols = list(dict.fromkeys(symbols))
    if not symbols:
        return pd.DataFrame()

    downloaded = yf.download(
        tickers=symbols,
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=auto_adjust,
        progress=progress,
        threads=True,
    )
    return normalize_downloaded_data(downloaded, symbols)


def normalize_downloaded_data(downloaded: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Convert yfinance output into a tidy, analysis-friendly DataFrame."""
    if downloaded.empty:
        return pd.DataFrame(
            columns=["date", "yf_symbol", "open", "high", "low", "close", "adj_close", "volume"]
        )

    if isinstance(downloaded.columns, pd.MultiIndex):
        frames = []
        for symbol in symbols:
            if symbol not in downloaded.columns.get_level_values(0):
                continue
            frame = downloaded[symbol].copy()
            frame["yf_symbol"] = symbol
            frames.append(frame.reset_index())
        combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        combined = downloaded.copy().reset_index()
        combined["yf_symbol"] = symbols[0]

    if combined.empty:
        return pd.DataFrame(
            columns=["date", "yf_symbol", "open", "high", "low", "close", "adj_close", "volume"]
        )

    combined.columns = [str(column).lower().replace(" ", "_") for column in combined.columns]
    if "adj_close" not in combined.columns and "adj_close*" in combined.columns:
        combined = combined.rename(columns={"adj_close*": "adj_close"})
    if "date" not in combined.columns and "datetime" in combined.columns:
        combined = combined.rename(columns={"datetime": "date"})

    ordered_columns = ["date", "yf_symbol", "open", "high", "low", "close", "adj_close", "volume"]
    available_columns = [column for column in ordered_columns if column in combined.columns]
    normalized = combined.loc[:, available_columns].copy()
    normalized["date"] = pd.to_datetime(normalized["date"])
    normalized = normalized.sort_values(["yf_symbol", "date"]).reset_index(drop=True)
    return normalized


def fetch_stocks_from_mapping(
    mapping_path: str | Path = DEFAULT_MAPPING_PATH,
    tickers: Iterable[str] | None = None,
    period: str = "1y",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch price history and enrich it with locally maintained stock metadata."""
    mapping = load_ticker_mapping(mapping_path)
    if tickers:
        requested = {ticker.upper().strip() for ticker in tickers}
        mapping = mapping[mapping["ticker"].isin(requested)].copy()

    prices = fetch_price_history(mapping["yf_symbol"].tolist(), period=period, interval=interval)
    if prices.empty:
        return pd.DataFrame(columns=ENRICHED_OUTPUT_COLUMNS)

    enriched = prices.merge(
        mapping[["ticker", "exchange", "sector", "market_cap_cr", "industry", "sub_category", "yf_symbol"]],
        on="yf_symbol",
        how="left",
    )
    return enriched.loc[:, ENRICHED_OUTPUT_COLUMNS].sort_values(["ticker", "date"]).reset_index(drop=True)


def save_price_history(data: pd.DataFrame, output_path: str | Path = DEFAULT_OUTPUT_PATH) -> Path:
    """Persist fetched data to disk for downstream screening workflows."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(output, index=False)
    return output


def cache_age_hours(cache_path: str | Path) -> float | None:
    """Return age of cache file in hours, or None if it doesn't exist."""
    p = Path(cache_path)
    if not p.exists():
        return None
    return (time.time() - p.stat().st_mtime) / 3600


def get_or_refresh_prices(
    mapping_path: str | Path = DEFAULT_MAPPING_PATH,
    cache_path: str | Path = DEFAULT_OUTPUT_PATH,
    max_age_hours: float = DEFAULT_CACHE_MAX_AGE_HOURS,
    tickers: Iterable[str] | None = None,
    period: str = "1y",
    interval: str = "1d",
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, bool]:
    """Return fresh price data, fetching from Yahoo Finance only when needed.

    Uses a local CSV cache. Re-fetches when:
      - cache file doesn't exist
      - cache is older than max_age_hours
      - force_refresh=True
      - tickers filter is active (can't reuse a different universe cache)

    Returns:
        (DataFrame, was_refreshed): was_refreshed=True means network was hit.
    """
    age = cache_age_hours(cache_path)
    tickers_list = list(tickers) if tickers else None
    cache_usable = (
        not force_refresh
        and tickers_list is None  # cache covers full universe; skip if filtered
        and age is not None
        and age < max_age_hours
    )

    if cache_usable:
        return pd.read_csv(cache_path, parse_dates=["date"]), False

    data = fetch_stocks_from_mapping(
        mapping_path=mapping_path,
        tickers=tickers_list,
        period=period,
        interval=interval,
    )
    if not data.empty and tickers_list is None:
        save_price_history(data, cache_path)

    return data, True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch NSE/BSE stock history using yfinance.")
    parser.add_argument(
        "--mapping",
        default=str(DEFAULT_MAPPING_PATH),
        help="Path to the local ticker mapping CSV.",
    )
    parser.add_argument(
        "--tickers",
        nargs="*",
        help="Optional list of base tickers to fetch, for example RELIANCE TCS INFY.",
    )
    parser.add_argument("--period", default="1y", help="yfinance period, for example 6mo, 1y, 5y, max.")
    parser.add_argument("--interval", default="1d", help="yfinance interval, for example 1d, 1wk, 1mo.")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Where to save the fetched CSV output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = fetch_stocks_from_mapping(
        mapping_path=args.mapping,
        tickers=args.tickers,
        period=args.period,
        interval=args.interval,
    )
    output_path = save_price_history(dataset, args.output)
    unique_tickers = dataset["ticker"].nunique() if not dataset.empty else 0
    print(f"Saved {len(dataset)} rows for {unique_tickers} stocks to {output_path}")


if __name__ == "__main__":
    main()
