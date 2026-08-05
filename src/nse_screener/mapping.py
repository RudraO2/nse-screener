from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

try:
    from .taxonomy import (
        EXPECTED_INDUSTRY_COUNT,
        EXPECTED_SECTOR_COUNT,
        SUPPORTED_EXCHANGES,
        TRADINGVIEW_SECTOR_INDUSTRY_COUNTS,
        normalize_label,
        normalized_sector_lookup,
    )
except ImportError:  # pragma: no cover - direct script execution fallback
    from taxonomy import (
        EXPECTED_INDUSTRY_COUNT,
        EXPECTED_SECTOR_COUNT,
        SUPPORTED_EXCHANGES,
        TRADINGVIEW_SECTOR_INDUSTRY_COUNTS,
        normalize_label,
        normalized_sector_lookup,
    )


DEFAULT_MAPPING_PATH = Path("tickers_mapping.csv")
REQUIRED_COLUMNS = {"ticker", "exchange", "sector", "market_cap_cr", "industry"}
OPTIONAL_COLUMNS = {"sub_category", "company_name", "isin", "yf_symbol", "classification_source"}
EXCHANGE_SUFFIX = {
    "NSE": ".NS",
    "BSE": ".BO",
}


@dataclass
class MappingSummary:
    row_count: int
    stock_count: int
    sector_count: int
    industry_count: int
    sub_category_count: int
    missing_sectors: list[str]


def build_yfinance_symbol(ticker: str, exchange: str) -> str:
    normalized_ticker = str(ticker).upper().strip()
    normalized_exchange = str(exchange).upper().strip()
    suffix = EXCHANGE_SUFFIX.get(normalized_exchange)
    if suffix is None:
        supported = ", ".join(sorted(EXCHANGE_SUFFIX))
        raise ValueError(f"Unsupported exchange '{exchange}'. Expected one of: {supported}")
    return f"{normalized_ticker}{suffix}"


def load_ticker_mapping(mapping_path: str | Path = DEFAULT_MAPPING_PATH) -> pd.DataFrame:
    mapping = pd.read_csv(mapping_path)
    missing = REQUIRED_COLUMNS - set(mapping.columns)
    if missing:
        missing_list = ", ".join(sorted(missing))
        raise ValueError(f"Ticker mapping file is missing required columns: {missing_list}")

    cleaned = mapping.copy()
    if "sub_category" not in cleaned.columns:
        cleaned["sub_category"] = cleaned["industry"]

    cleaned["ticker"] = cleaned["ticker"].astype(str).str.upper().str.strip()
    cleaned["exchange"] = cleaned["exchange"].astype(str).str.upper().str.strip()
    if "company_name" in cleaned.columns:
        cleaned["company_name"] = cleaned["company_name"].fillna("").astype(str).map(normalize_label)
    if "isin" in cleaned.columns:
        cleaned["isin"] = cleaned["isin"].fillna("").astype(str).str.upper().str.strip()
    cleaned["sector"] = cleaned["sector"].map(normalize_label)
    cleaned["industry"] = cleaned["industry"].map(normalize_label)
    cleaned["sub_category"] = (
        cleaned["sub_category"]
        .fillna(cleaned["industry"])
        .astype(str)
        .map(normalize_label)
    )
    cleaned.loc[cleaned["sub_category"] == "", "sub_category"] = cleaned["industry"]
    if "classification_source" in cleaned.columns:
        cleaned["classification_source"] = (
            cleaned["classification_source"].fillna("").astype(str).map(normalize_label)
        )

    cleaned["market_cap_cr"] = pd.to_numeric(cleaned["market_cap_cr"], errors="coerce")
    if cleaned["market_cap_cr"].isna().any():
        bad_rows = cleaned.index[cleaned["market_cap_cr"].isna()].tolist()
        raise ValueError(f"Invalid market_cap_cr values detected in rows: {bad_rows}")

    if "yf_symbol" in cleaned.columns:
        explicit_symbols = cleaned["yf_symbol"].fillna("").astype(str).str.upper().str.strip()
    else:
        explicit_symbols = pd.Series("", index=cleaned.index, dtype="object")
    derived_symbols = cleaned.apply(
        lambda row: build_yfinance_symbol(row["ticker"], row["exchange"]),
        axis=1,
    )
    cleaned["yf_symbol"] = explicit_symbols.where(explicit_symbols != "", derived_symbols)
    validate_mapping(cleaned)
    return cleaned


def validate_mapping(mapping: pd.DataFrame) -> None:
    invalid_exchanges = sorted(set(mapping["exchange"]) - SUPPORTED_EXCHANGES)
    if invalid_exchanges:
        invalid_list = ", ".join(invalid_exchanges)
        raise ValueError(f"Unsupported exchange values found: {invalid_list}")

    duplicated_rows = mapping.duplicated(subset=["ticker", "exchange"], keep=False)
    if duplicated_rows.any():
        duplicates = mapping.loc[duplicated_rows, ["ticker", "exchange"]].drop_duplicates()
        duplicate_list = ", ".join(
            f"{row.ticker}:{row.exchange}"
            for row in duplicates.itertuples(index=False)
        )
        raise ValueError(f"Duplicate ticker/exchange rows found: {duplicate_list}")

    sector_lookup = normalized_sector_lookup()
    invalid_sectors = sorted(
        {
            sector
            for sector in mapping["sector"]
            if sector.casefold() not in sector_lookup
        }
    )
    if invalid_sectors:
        invalid_list = ", ".join(invalid_sectors)
        raise ValueError(f"Unknown TradingView sectors found: {invalid_list}")

    invalid_symbols = sorted(
        {
            str(symbol)
            for symbol, exchange in zip(mapping["yf_symbol"], mapping["exchange"], strict=False)
            if not str(symbol).endswith(EXCHANGE_SUFFIX[exchange])
        }
    )
    if invalid_symbols:
        invalid_list = ", ".join(invalid_symbols[:10])
        raise ValueError(f"Invalid yfinance symbols found for exchange suffixes: {invalid_list}")

    mapping["sector"] = mapping["sector"].map(lambda value: sector_lookup[value.casefold()])


def summarize_mapping(mapping: pd.DataFrame) -> MappingSummary:
    present_sectors = {sector for sector in mapping["sector"].dropna().unique()}
    missing_sectors = sorted(set(TRADINGVIEW_SECTOR_INDUSTRY_COUNTS) - present_sectors)
    return MappingSummary(
        row_count=len(mapping),
        stock_count=mapping["ticker"].nunique(),
        sector_count=len(present_sectors),
        industry_count=mapping["industry"].nunique(),
        sub_category_count=mapping["sub_category"].nunique(),
        missing_sectors=missing_sectors,
    )


def format_summary(summary: MappingSummary) -> str:
    missing_display = ", ".join(summary.missing_sectors) if summary.missing_sectors else "None"
    return "\n".join(
        [
            f"Rows: {summary.row_count}",
            f"Unique tickers: {summary.stock_count}",
            f"Sectors present: {summary.sector_count}/{EXPECTED_SECTOR_COUNT}",
            f"Industries present: {summary.industry_count}/{EXPECTED_INDUSTRY_COUNT}",
            f"Sub-categories present: {summary.sub_category_count}",
            f"Missing sectors: {missing_display}",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate the local TradingView-style ticker mapping file.")
    parser.add_argument(
        "--mapping",
        default=str(DEFAULT_MAPPING_PATH),
        help="Path to the local ticker mapping CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mapping = load_ticker_mapping(args.mapping)
    print(format_summary(summarize_mapping(mapping)))


if __name__ == "__main__":
    main()
