from __future__ import annotations

"""TradingView India sector taxonomy reference verified on 2026-04-17."""


TRADINGVIEW_SECTOR_INDUSTRY_COUNTS: dict[str, int] = {
    "Finance": 11,
    "Producer Manufacturing": 9,
    "Technology Services": 4,
    "Non-Energy Minerals": 5,
    "Energy Minerals": 4,
    "Consumer Durables": 8,
    "Consumer Non-Durables": 9,
    "Health Technology": 5,
    "Utilities": 4,
    "Process Industries": 8,
    "Communications": 3,
    "Electronic Technology": 8,
    "Industrial Services": 5,
    "Transportation": 6,
    "Retail Trade": 9,
    "Health Services": 2,
    "Consumer Services": 8,
    "Distribution Services": 4,
    "Commercial Services": 5,
    "Miscellaneous": 2,
}

EXPECTED_SECTOR_COUNT = 20
EXPECTED_INDUSTRY_COUNT = sum(TRADINGVIEW_SECTOR_INDUSTRY_COUNTS.values())
SUPPORTED_EXCHANGES = {"NSE", "BSE"}


def normalize_label(value: str) -> str:
    """Normalize taxonomy labels while preserving user-facing capitalization."""
    return " ".join(str(value).strip().split())


def normalized_sector_lookup() -> dict[str, str]:
    """Map lowercase sector labels to their canonical TradingView names."""
    return {
        sector.casefold(): sector
        for sector in TRADINGVIEW_SECTOR_INDUSTRY_COUNTS
    }
