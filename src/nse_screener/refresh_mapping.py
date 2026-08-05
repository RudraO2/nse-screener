from __future__ import annotations

import argparse
import io
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yfinance as yf

try:
    from .mapping import DEFAULT_MAPPING_PATH, load_ticker_mapping
    from .taxonomy import SUPPORTED_EXCHANGES, normalize_label
except ImportError:  # pragma: no cover - direct script execution fallback
    from mapping import DEFAULT_MAPPING_PATH, load_ticker_mapping
    from taxonomy import SUPPORTED_EXCHANGES, normalize_label


DEFAULT_CACHE_PATH = Path("data/reference/company_metadata_cache.csv")
DEFAULT_BACKUP_DIR = Path("data/reference/backups")
NSE_EQUITY_LIST_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
BSE_BHAVCOPY_PAGE_URL = "https://www.bseindia.com/markets/MarketInfo/BhavCopy.aspx?ln=en-us"
BSE_BHAVCOPY_URL_PATTERN = re.compile(
    r"https://www\.bseindia\.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_(\d{8})_F_0000\.CSV",
    re.IGNORECASE,
)
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.bseindia.com/",
}
BSE_EQUITY_SERIES = {"A", "B", "M", "MT", "P", "T", "X", "XT", "Z"}
NON_EQUITY_NAME_PATTERN = re.compile(
    r"\b(?:MUTUAL FUND|ETF|NCD|DEBENTURE|BOND|COMMERCIAL PAPER|CERTIFICATE OF DEPOSIT|CUSTODIAN FUND)\b|SOVEREIGN GOLD",
    re.IGNORECASE,
)
NON_EQUITY_TICKER_PATTERN = re.compile(r"^\d{2}[A-Z]")
RETRYABLE_YAHOO_ERRORS = ("Invalid Crumb", "Too Many Requests", "Rate limited", "Unauthorized")
MAX_METADATA_RETRIES = 3
FINAL_COLUMN_ORDER = [
    "ticker",
    "exchange",
    "yf_symbol",
    "company_name",
    "isin",
    "sector",
    "market_cap_cr",
    "industry",
    "sub_category",
    "classification_source",
]


YAHOO_SECTOR_TO_TRADINGVIEW = {
    "basic materials": "Process Industries",
    "communication services": "Communications",
    "consumer cyclical": "Consumer Durables",
    "consumer defensive": "Consumer Non-Durables",
    "energy": "Energy Minerals",
    "financial services": "Finance",
    "healthcare": "Health Technology",
    "industrials": "Producer Manufacturing",
    "real estate": "Finance",
    "technology": "Technology Services",
    "utilities": "Utilities",
}

INDUSTRY_KEYWORD_TO_TRADINGVIEW: tuple[tuple[str, str], ...] = (
    ("bank", "Finance"),
    ("insurance", "Finance"),
    ("capital market", "Finance"),
    ("asset management", "Finance"),
    ("credit service", "Finance"),
    ("financial", "Finance"),
    ("investment", "Finance"),
    ("real estate", "Finance"),
    ("information technology service", "Technology Services"),
    ("software", "Technology Services"),
    ("it service", "Technology Services"),
    ("internet content", "Technology Services"),
    ("telecom service", "Communications"),
    ("broadcast", "Communications"),
    ("publishing", "Communications"),
    ("entertainment", "Communications"),
    ("semiconductor", "Electronic Technology"),
    ("electronic", "Electronic Technology"),
    ("computer hardware", "Electronic Technology"),
    ("telecommunication equipment", "Electronic Technology"),
    ("oil & gas", "Energy Minerals"),
    ("thermal coal", "Energy Minerals"),
    ("uranium", "Energy Minerals"),
    ("steel", "Non-Energy Minerals"),
    ("aluminum", "Non-Energy Minerals"),
    ("copper", "Non-Energy Minerals"),
    ("gold", "Non-Energy Minerals"),
    ("silver", "Non-Energy Minerals"),
    ("mining", "Non-Energy Minerals"),
    ("cement", "Non-Energy Minerals"),
    ("building material", "Non-Energy Minerals"),
    ("chemical", "Process Industries"),
    ("fertilizer", "Process Industries"),
    ("packaging", "Process Industries"),
    ("paper", "Process Industries"),
    ("forest product", "Process Industries"),
    ("farm & heavy construction", "Producer Manufacturing"),
    ("auto manufacturer", "Producer Manufacturing"),
    ("auto part", "Producer Manufacturing"),
    ("specialty industrial machinery", "Producer Manufacturing"),
    ("aerospace & defense", "Producer Manufacturing"),
    ("engineering & construction", "Industrial Services"),
    ("oilfield service", "Industrial Services"),
    ("rental & leasing service", "Industrial Services"),
    ("consulting", "Industrial Services"),
    ("business equipment", "Industrial Services"),
    ("railroad", "Transportation"),
    ("airline", "Transportation"),
    ("trucking", "Transportation"),
    ("marine shipping", "Transportation"),
    ("air freight", "Transportation"),
    ("logistics", "Transportation"),
    ("travel service", "Transportation"),
    ("specialty retail", "Retail Trade"),
    ("internet retail", "Retail Trade"),
    ("department store", "Retail Trade"),
    ("home improvement retail", "Retail Trade"),
    ("grocery store", "Retail Trade"),
    ("pharmaceutical retailer", "Retail Trade"),
    ("restaurant", "Consumer Services"),
    ("hotel", "Consumer Services"),
    ("education & training service", "Consumer Services"),
    ("leisure", "Consumer Services"),
    ("apparel manufacturing", "Consumer Non-Durables"),
    ("household & personal product", "Consumer Non-Durables"),
    ("beverage", "Consumer Non-Durables"),
    ("food", "Consumer Non-Durables"),
    ("tobacco", "Consumer Non-Durables"),
    ("drug manufacturer", "Health Technology"),
    ("biotechnology", "Health Technology"),
    ("medical device", "Health Technology"),
    ("diagnostics & research", "Health Services"),
    ("medical care facilit", "Health Services"),
    ("healthcare plan", "Health Services"),
    ("hospital", "Health Services"),
    ("utility", "Utilities"),
    ("independent power producer", "Utilities"),
    ("renewable utilit", "Utilities"),
    ("gas distribution", "Utilities"),
    ("water utilit", "Utilities"),
    ("distribution", "Distribution Services"),
    ("trading compan", "Distribution Services"),
    ("wholesale", "Distribution Services"),
    ("commercial service", "Commercial Services"),
    ("professional service", "Commercial Services"),
    ("advertising agenc", "Commercial Services"),
    ("staffing & employment service", "Commercial Services"),
    ("security & protection service", "Commercial Services"),
)


# Patterns matched against company names to infer TradingView sector.
# Ordered from most-specific phrase to least-specific single word to minimize false positives.
_NAME_SECTOR_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Finance
    (re.compile(r"housing\s+finance|home\s+loan|mortgage", re.I), "Finance"),
    (re.compile(r"asset\s+management|wealth\s+management|portfolio\s+management", re.I), "Finance"),
    (re.compile(r"stock\s+broker|broking|brokerage|sub.?broker", re.I), "Finance"),
    (re.compile(r"general\s+insurance|life\s+insurance|reinsurance", re.I), "Finance"),
    (re.compile(r"\bmicro.?finance\b", re.I), "Finance"),
    (re.compile(r"\b(?:bank|banking)\b", re.I), "Finance"),
    (re.compile(r"\binsurance\b", re.I), "Finance"),
    (re.compile(r"\bfinanciers?\b|\bfinancial\b|\bfintech\b|\bfinance\b", re.I), "Finance"),
    (re.compile(r"\bsecurities\b|\binvestment\b", re.I), "Finance"),
    (re.compile(r"\bcapital\s+(?:limited|ltd|markets?)\b", re.I), "Finance"),
    (re.compile(r"real\s+estate|realty|\bproperties\s+(?:limited|ltd)\b|\bdevelopers?\s+(?:limited|ltd)\b", re.I), "Finance"),
    # Health Technology
    (re.compile(r"\bpharma\b|pharmaceutical", re.I), "Health Technology"),
    (re.compile(r"biotech|bioscience|biopharma|life\s+science|therapeutics|biologics", re.I), "Health Technology"),
    (re.compile(r"\bdrugs?\s+(?:limited|ltd)\b|medical\s+device", re.I), "Health Technology"),
    # Health Services
    (re.compile(r"\bhospitals?\s+(?:limited|ltd)\b|super\s+speciality\s+hospital", re.I), "Health Services"),
    (re.compile(r"\bclinic\b|\bnursing\s+home\b|diagnostic|\bDx\b|patholog|radiology|imaging", re.I), "Health Services"),
    (re.compile(r"eye\s*care|dental|healthcare\s+services", re.I), "Health Services"),
    # Technology Services
    (re.compile(r"\bsoftware\b|\binfotech\b|it\s+services|tech\s+solutions", re.I), "Technology Services"),
    (re.compile(r"technologies\s+(?:limited|ltd|pvt|india)|technology\s+(?:limited|ltd|pvt|india)", re.I), "Technology Services"),
    (re.compile(r"e.?commerce|digital\s+(?:solutions|services|platform|marketing)", re.I), "Technology Services"),
    (re.compile(r"cybersecurity|cloud\s+(?:solutions|services)", re.I), "Technology Services"),
    # Electronic Technology
    (re.compile(r"semiconductor|printed\s+circuit|electronic\s+component|\bpcb\b", re.I), "Electronic Technology"),
    (re.compile(r"\belectronics\s+(?:limited|ltd|india)\b", re.I), "Electronic Technology"),
    # Energy Minerals
    (re.compile(r"\bpetroleum\b|oil\s+(?:&|and)\s+gas|oil\s+(?:limited|ltd)|gas\s+(?:limited|ltd|india)\b", re.I), "Energy Minerals"),
    (re.compile(r"\bcoal\b|lignite|coking\s+coal", re.I), "Energy Minerals"),
    # Non-Energy Minerals
    (re.compile(r"sponge\s+iron|iron\s+(?:&|and)\s+steel|\bsteel\b", re.I), "Non-Energy Minerals"),
    (re.compile(r"\bmining\b|\bminerals?\s+(?:limited|ltd)\b", re.I), "Non-Energy Minerals"),
    (re.compile(r"\bcopper\b|\balumini?um\b|\bzinc\b", re.I), "Non-Energy Minerals"),
    (re.compile(r"\bcement\b|\bgranite\b|\bmarble\b|\blimestone\b", re.I), "Non-Energy Minerals"),
    # Process Industries
    (re.compile(r"speciality\s+chemical|specialty\s+chemical|agro.?chemical|pesticide|herbicide|fungicide", re.I), "Process Industries"),
    (re.compile(r"\bchemical\b|\bchemicals\b|\bfertili[sz]ers?\b", re.I), "Process Industries"),
    (re.compile(r"\bpolymer\b|\bplastics?\b|\brubber\b|\bpackaging\b", re.I), "Process Industries"),
    (re.compile(r"\bpaints?\b|\bcoatings?\b|\bdyes?\b|\bpigments?\b|\badhesive\b", re.I), "Process Industries"),
    (re.compile(r"\bpaper\b|\bpulp\b|\btissue\b", re.I), "Process Industries"),
    # Consumer Non-Durables
    (re.compile(r"\bfoods?\s+(?:products?|processing|industries|limited|ltd)\b|\bfood\s+(?:&|and)\s+beverages?\b", re.I), "Consumer Non-Durables"),
    (re.compile(r"\bbeverages?\b|\bdairy\b|\bmilk\b|\bsugar\b|\bedible\b", re.I), "Consumer Non-Durables"),
    (re.compile(r"\btobacco\b|\bcigarette\b|\bbrewery\b|\bdistillery\b", re.I), "Consumer Non-Durables"),
    (re.compile(r"\bgarments?\b|\bapparel\b|\btextile\b|\bfashion\b|\bspinning\b|\bweaving\b", re.I), "Consumer Non-Durables"),
    (re.compile(r"\bsoap\b|\bcosmetics?\b|\bpersonal\s+care\b|\bdetergent\b|\bhygiene\b", re.I), "Consumer Non-Durables"),
    # Consumer Durables
    (re.compile(r"\bautomobiles?\b|two.?wheeler|motorcycle|\bpassenger\s+vehicle\b", re.I), "Consumer Durables"),
    (re.compile(r"home\s+appliance|air\s+conditioner|\brefrigerator\b|consumer\s+electronic", re.I), "Consumer Durables"),
    (re.compile(r"\btiles?\s+(?:limited|ltd|india)\b|\bsanitaryware\b|\bceramics?\s+(?:limited|ltd)\b|\bfurniture\b|\blaminate\b", re.I), "Consumer Durables"),
    # Producer Manufacturing
    (re.compile(r"auto\s+(?:ancillar|component|part)", re.I), "Producer Manufacturing"),
    (re.compile(r"\bcastings?\b|\bforgings?\b|\bstampings?\b", re.I), "Producer Manufacturing"),
    (re.compile(r"industrial\s+machinery|\bmachine\s+tools?\b|\bpumps?\s+(?:limited|ltd)\b|\bvalves?\s+(?:limited|ltd)\b", re.I), "Producer Manufacturing"),
    (re.compile(r"\baerospace\b|\bdefence\b|\bdefense\b", re.I), "Producer Manufacturing"),
    (re.compile(r"\bgears?\b|\bbearings?\b|\bsprocket\b|\bcrankshaft\b", re.I), "Producer Manufacturing"),
    # Industrial Services
    (re.compile(r"engineering\s+(?:&|and)\s+construction|\bepc\b|\bturnkey\b", re.I), "Industrial Services"),
    (re.compile(r"\binfra(?:structure)?\s+(?:engineering|limited|ltd|pvt|india|projects?)\b|\binfra\s+engineering\b", re.I), "Industrial Services"),
    (re.compile(r"\bconstruction\s+(?:limited|ltd|pvt|company)\b", re.I), "Industrial Services"),
    (re.compile(r"facility\s+(?:management|services?)|oilfield\s+service", re.I), "Industrial Services"),
    # Transportation
    (re.compile(r"\bairlines?\b|\baviation\b|\bairport\b", re.I), "Transportation"),
    (re.compile(r"\bshipping\b|\bcontainer\s+(?:line|corp|corporation)\b|\bmarine\b", re.I), "Transportation"),
    (re.compile(r"\blogistics\b|\bfreight\b|\bcargo\b|\bcourier\b", re.I), "Transportation"),
    (re.compile(r"\btransport\s+(?:limited|ltd|corporation|corp)\b", re.I), "Transportation"),
    # Utilities
    (re.compile(r"solar\s+(?:energy|power)|wind\s+(?:energy|power)|renewable\s+energy|hydro\s*power", re.I), "Utilities"),
    (re.compile(r"\bpower\s+(?:limited|ltd|corp|corporation|generation|supply)\b|\bpower\s+grid\b|\belectricity\b", re.I), "Utilities"),
    (re.compile(r"city\s+gas|gas\s+distribution|piped\s+(?:natural\s+)?gas", re.I), "Utilities"),
    # Communications
    (re.compile(r"\btelecom\b|telecommunication", re.I), "Communications"),
    (re.compile(r"\bmedia\s+(?:limited|ltd|network|group)\b|\bbroadcast\b|\bnews\s+(?:network|channel)\b", re.I), "Communications"),
    (re.compile(r"\bentertainment\s+(?:limited|ltd)\b|\bstudios?\s+(?:limited|ltd)\b|\bfilms?\s+(?:limited|ltd)\b|\bcinema\b", re.I), "Communications"),
    (re.compile(r"\bpublishing\b|\bpublication\b|\bnewspaper\b", re.I), "Communications"),
    # Retail Trade
    (re.compile(r"\bretail\s+(?:limited|ltd|india)\b|\bsupermarket\b|\bhypermarket\b", re.I), "Retail Trade"),
    # Consumer Services
    (re.compile(r"\bhotels?\s+(?:limited|ltd|india|&|resorts?)\b|\bhospitality\b|\bresorts?\s+(?:limited|ltd)\b", re.I), "Consumer Services"),
    (re.compile(r"\brestaurant\b|\bdining\b", re.I), "Consumer Services"),
    (re.compile(r"travel\s+(?:&|and)\s+tourism|\btourism\b|\btravel\s+(?:agency|services?|solutions)\b", re.I), "Consumer Services"),
    (re.compile(r"\beducation\b|\bschool\b|\bcollege\b|\buniversity\b|\bcoaching\b|\bedtech\b", re.I), "Consumer Services"),
    # Distribution Services
    (re.compile(r"\bwholesale\s+(?:limited|ltd)\b|\bdistributor\b|\btrading\s+company\b", re.I), "Distribution Services"),
    # Commercial Services
    (re.compile(r"\bstaffing\b|\bmanpower\b|human\s+resources?\s+(?:limited|ltd)\b", re.I), "Commercial Services"),
    (re.compile(r"\badvertising\b|\bmarketing\s+(?:limited|ltd)\b", re.I), "Commercial Services"),
    (re.compile(r"security\s+services?\s+(?:limited|ltd)\b", re.I), "Commercial Services"),
]


def classify_by_company_name(name: str) -> tuple[str, str] | None:
    """Infer TradingView sector from a company name using keyword patterns.

    Returns (sector, 'name_keyword') or None if no confident match is found.
    """
    if not name or not name.strip():
        return None
    for pattern, sector in _NAME_SECTOR_PATTERNS:
        if pattern.search(name):
            return sector, "name_keyword"
    return None


@dataclass
class RefreshSummary:
    row_count: int
    unique_companies: int
    unique_sectors: int
    added_rows: int
    removed_rows: int
    manual_rows: int
    auto_rows: int
    name_keyword_rows: int
    fallback_rows: int
    non_equity_removed: int
    stale_cache_rows: int
    output_path: Path


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(DEFAULT_HEADERS)
    return session


def read_csv_bytes(payload: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(payload))


def coalesce_series(*series: pd.Series) -> pd.Series:
    result = None
    for candidate in series:
        current = candidate.copy()
        current = current.where(~current.isna(), None)
        if current.dtype == "object":
            current = current.map(
                lambda value: None
                if value is None or (isinstance(value, str) and value.strip() == "")
                else value
            )
        result = current if result is None else result.combine_first(current)
    if result is None:
        raise ValueError("Expected at least one series to coalesce.")
    return result


def normalize_optional_text(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return normalize_label(str(value))


def to_crore(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    if numeric <= 0:
        return None
    return round(numeric / 10_000_000, 2)


def infer_tradingview_sector(yahoo_sector: str, yahoo_industry: str) -> tuple[str, str]:
    normalized_sector = normalize_optional_text(yahoo_sector).casefold()
    normalized_industry = normalize_optional_text(yahoo_industry).casefold()

    for keyword, sector in INDUSTRY_KEYWORD_TO_TRADINGVIEW:
        if keyword in normalized_industry:
            return sector, "industry_keyword"

    mapped_sector = YAHOO_SECTOR_TO_TRADINGVIEW.get(normalized_sector)
    if mapped_sector:
        return mapped_sector, "sector_crosswalk"

    return "Miscellaneous", "fallback"


def is_retryable_yahoo_error(message: str) -> bool:
    return any(fragment in message for fragment in RETRYABLE_YAHOO_ERRORS)


def fetch_nse_universe(session: requests.Session) -> pd.DataFrame:
    response = session.get(NSE_EQUITY_LIST_URL, timeout=60)
    response.raise_for_status()
    listing = read_csv_bytes(response.content)
    listing.columns = [str(column).strip() for column in listing.columns]
    listing = listing[listing["SERIES"].astype(str).str.strip().eq("EQ")].copy()
    listing["ticker"] = listing["SYMBOL"].astype(str).str.upper().str.strip()
    listing["exchange"] = "NSE"
    listing["company_name"] = listing["NAME OF COMPANY"].map(normalize_label)
    listing["isin"] = listing["ISIN NUMBER"].astype(str).str.upper().str.strip()
    listing = listing[listing["isin"].str.startswith("INE")].copy()
    listing["yf_symbol"] = listing["ticker"] + ".NS"
    listing["alt_yf_symbol"] = ""
    listing["listing_source"] = "NSE_EQUITY_L"
    return listing[["ticker", "exchange", "company_name", "isin", "yf_symbol", "alt_yf_symbol", "listing_source"]]


def fetch_bse_bhavcopy_url(session: requests.Session) -> tuple[str, str]:
    response = session.get(BSE_BHAVCOPY_PAGE_URL, timeout=60)
    response.raise_for_status()
    matches = BSE_BHAVCOPY_URL_PATTERN.findall(response.text)
    if not matches:
        raise ValueError("Could not locate the latest BSE equity bhavcopy link on the official page.")
    latest_date = max(matches)
    return (
        f"https://www.bseindia.com/download/BhavCopy/Equity/BhavCopy_BSE_CM_0_0_0_{latest_date}_F_0000.CSV",
        latest_date,
    )


def fetch_bse_universe(session: requests.Session) -> pd.DataFrame:
    url, as_of = fetch_bse_bhavcopy_url(session)
    response = session.get(url, timeout=60)
    response.raise_for_status()
    listing = read_csv_bytes(response.content)
    listing["FinInstrmTp"] = listing["FinInstrmTp"].astype(str).str.upper().str.strip()
    listing["Sgmt"] = listing["Sgmt"].astype(str).str.upper().str.strip()
    listing["SctySrs"] = listing["SctySrs"].astype(str).str.upper().str.strip()
    listing = listing[
        listing["Sgmt"].eq("CM")
        & listing["FinInstrmTp"].eq("STK")
        & listing["SctySrs"].isin(BSE_EQUITY_SERIES)
        & listing["TckrSymb"].notna()
    ].copy()
    listing["ticker"] = listing["TckrSymb"].astype(str).str.upper().str.strip()
    listing = listing[listing["ticker"] != ""].copy()
    listing["exchange"] = "BSE"
    listing["company_name"] = listing["FinInstrmNm"].map(normalize_label)
    listing["isin"] = listing["ISIN"].fillna("").astype(str).str.upper().str.strip()
    listing = listing[listing["isin"].str.startswith("INE")].copy()
    listing = listing[~listing["company_name"].str.contains(NON_EQUITY_NAME_PATTERN, na=False)].copy()
    listing["bse_code"] = listing["FinInstrmId"].fillna("").astype(str).str.strip()
    listing["yf_symbol"] = listing["ticker"] + ".BO"
    listing["alt_yf_symbol"] = listing["bse_code"].map(lambda value: f"{value}.BO" if value else "")
    listing["listing_source"] = f"BSE_BHAVCOPY_{as_of}"
    listing["volume_rank"] = pd.to_numeric(listing["TtlTradgVol"], errors="coerce").fillna(0)
    listing = listing.sort_values(["ticker", "volume_rank"], ascending=[True, False])
    listing = listing.drop_duplicates(subset=["ticker", "exchange"], keep="first")
    return listing[["ticker", "exchange", "company_name", "isin", "yf_symbol", "alt_yf_symbol", "listing_source"]]


def build_live_universe(include_nse: bool, include_bse: bool) -> pd.DataFrame:
    if not include_nse and not include_bse:
        supported = ", ".join(sorted(SUPPORTED_EXCHANGES))
        raise ValueError(f"At least one exchange must be selected. Supported: {supported}")

    session = make_session()
    frames: list[pd.DataFrame] = []
    if include_nse:
        frames.append(fetch_nse_universe(session))
    if include_bse:
        frames.append(fetch_bse_universe(session))

    universe = pd.concat(frames, ignore_index=True)
    universe["company_name"] = universe["company_name"].map(normalize_optional_text)
    universe["isin"] = universe["isin"].fillna("").astype(str).str.upper().str.strip()
    universe["entity_key"] = universe["isin"].where(
        universe["isin"].str.match(r"^[A-Z0-9]{12}$"),
        universe["exchange"] + ":" + universe["ticker"],
    )
    return universe.sort_values(["exchange", "ticker"]).reset_index(drop=True)


def load_existing_mapping_for_refresh(mapping_path: Path) -> pd.DataFrame:
    if not mapping_path.exists():
        return pd.DataFrame(columns=FINAL_COLUMN_ORDER)

    existing = pd.read_csv(mapping_path)
    for column in FINAL_COLUMN_ORDER:
        if column not in existing.columns:
            existing[column] = pd.NA
    existing["ticker"] = existing["ticker"].astype(str).str.upper().str.strip()
    existing["exchange"] = existing["exchange"].astype(str).str.upper().str.strip()
    existing["sector"] = existing["sector"].map(normalize_optional_text)
    existing["industry"] = existing["industry"].map(normalize_optional_text)
    existing["sub_category"] = existing["sub_category"].map(normalize_optional_text)
    existing["company_name"] = existing["company_name"].map(normalize_optional_text)
    existing["isin"] = existing["isin"].fillna("").astype(str).str.upper().str.strip()
    existing["yf_symbol"] = existing["yf_symbol"].fillna("").astype(str).str.upper().str.strip()
    existing["classification_source"] = existing["classification_source"].map(normalize_optional_text)
    existing.loc[
        existing["classification_source"].eq("")
        & existing["sector"].astype(str).str.strip().ne(""),
        "classification_source",
    ] = "manual"
    existing["market_cap_cr"] = pd.to_numeric(existing["market_cap_cr"], errors="coerce")
    return existing[FINAL_COLUMN_ORDER].drop_duplicates(subset=["ticker", "exchange"], keep="last")


def load_metadata_cache(cache_path: Path) -> pd.DataFrame:
    if not cache_path.exists():
        return pd.DataFrame(
            columns=[
                "entity_key",
                "resolved_yf_symbol",
                "long_name",
                "market_cap_cr",
                "yahoo_sector",
                "yahoo_industry",
                "tradingview_sector",
                "classification_source",
                "metadata_refreshed_on",
                "error",
            ]
        )

    cached = pd.read_csv(cache_path)
    expected_columns = {
        "entity_key",
        "resolved_yf_symbol",
        "long_name",
        "market_cap_cr",
        "yahoo_sector",
        "yahoo_industry",
        "tradingview_sector",
        "classification_source",
        "metadata_refreshed_on",
        "error",
    }
    missing = expected_columns - set(cached.columns)
    if missing:
        raise ValueError(f"Metadata cache is missing columns: {', '.join(sorted(missing))}")

    cached["entity_key"] = cached["entity_key"].astype(str)
    cached["resolved_yf_symbol"] = cached["resolved_yf_symbol"].fillna("").astype(str).str.upper().str.strip()
    cached["metadata_refreshed_on"] = pd.to_datetime(cached["metadata_refreshed_on"], errors="coerce")
    cached["market_cap_cr"] = pd.to_numeric(cached["market_cap_cr"], errors="coerce")
    cached["yahoo_sector"] = cached["yahoo_sector"].map(normalize_optional_text)
    cached["yahoo_industry"] = cached["yahoo_industry"].map(normalize_optional_text)
    cached["tradingview_sector"] = cached["tradingview_sector"].map(normalize_optional_text)
    cached["classification_source"] = cached["classification_source"].map(normalize_optional_text)
    cached["long_name"] = cached["long_name"].map(normalize_optional_text)
    cached["error"] = cached["error"].fillna("").astype(str)
    cached = cached.sort_values("metadata_refreshed_on").drop_duplicates(subset=["entity_key"], keep="last")
    return cached


def extract_market_cap_from_fast_info(ticker: yf.Ticker) -> float | None:
    try:
        fast_info = ticker.fast_info
    except Exception:
        return None

    if fast_info is None:
        return None

    if hasattr(fast_info, "get"):
        value = fast_info.get("marketCap") or fast_info.get("market_cap")
        if value:
            return float(value)

    try:
        return float(fast_info["marketCap"])
    except Exception:
        return None


def fetch_single_metadata(entity_key: str, primary_symbol: str, alternate_symbol: str) -> dict[str, Any]:
    attempted_symbols = [primary_symbol]
    if alternate_symbol and alternate_symbol != primary_symbol:
        attempted_symbols.append(alternate_symbol)

    last_error = ""
    for symbol in attempted_symbols:
        for attempt in range(1, MAX_METADATA_RETRIES + 1):
            try:
                ticker = yf.Ticker(symbol)
                info = ticker.get_info() or {}
                market_cap = info.get("marketCap") or extract_market_cap_from_fast_info(ticker)
                yahoo_sector = normalize_optional_text(info.get("sector"))
                yahoo_industry = normalize_optional_text(info.get("industry"))
                long_name = normalize_optional_text(info.get("longName") or info.get("shortName"))
                if market_cap or yahoo_sector or yahoo_industry or long_name:
                    tradingview_sector, classification_source = infer_tradingview_sector(
                        yahoo_sector,
                        yahoo_industry,
                    )
                    return {
                        "entity_key": entity_key,
                        "resolved_yf_symbol": symbol,
                        "long_name": long_name,
                        "market_cap_cr": to_crore(market_cap),
                        "yahoo_sector": yahoo_sector,
                        "yahoo_industry": yahoo_industry,
                        "tradingview_sector": tradingview_sector,
                        "classification_source": classification_source,
                        "metadata_refreshed_on": pd.Timestamp.now(tz="UTC").normalize(),
                        "error": "",
                    }
                break
            except Exception as exc:  # pragma: no cover - network volatility
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt >= MAX_METADATA_RETRIES or not is_retryable_yahoo_error(last_error):
                    break
                time.sleep(attempt)

    return {
        "entity_key": entity_key,
        "resolved_yf_symbol": primary_symbol,
        "long_name": "",
        "market_cap_cr": None,
        "yahoo_sector": "",
        "yahoo_industry": "",
        "tradingview_sector": "Miscellaneous",
        "classification_source": "fallback",
        "metadata_refreshed_on": pd.Timestamp.now(tz="UTC").normalize(),
        "error": last_error,
    }


def choose_metadata_targets(universe: pd.DataFrame) -> pd.DataFrame:
    ranked = universe.copy()
    ranked["exchange_rank"] = ranked["exchange"].map({"NSE": 0, "BSE": 1}).fillna(9)
    ranked = ranked.sort_values(["entity_key", "exchange_rank", "ticker"])
    return ranked.drop_duplicates(subset=["entity_key"], keep="first")[
        ["entity_key", "yf_symbol", "alt_yf_symbol"]
    ]


def refresh_metadata_cache(
    universe: pd.DataFrame,
    cache_path: Path,
    stale_days: int,
    force_refresh: bool,
    workers: int,
    limit: int | None,
) -> tuple[pd.DataFrame, int]:
    cache = load_metadata_cache(cache_path)
    targets = choose_metadata_targets(universe)
    today = pd.Timestamp.now(tz="UTC").normalize()
    if cache.empty:
        stale_keys: set[str] = set(targets["entity_key"])
    else:
        cache = cache.set_index("entity_key", drop=False)
        stale_cutoff = today - pd.Timedelta(days=stale_days)
        stale_mask = cache["metadata_refreshed_on"].isna() | (cache["metadata_refreshed_on"] < stale_cutoff)
        stale_mask |= cache["error"].fillna("").astype(str).str.strip().ne("")
        stale_keys = set(cache.loc[stale_mask, "entity_key"])
        missing_keys = set(targets["entity_key"]) - set(cache.index)
        stale_keys |= missing_keys
        if force_refresh:
            stale_keys = set(targets["entity_key"])

    ordered_targets = targets[targets["entity_key"].isin(stale_keys)].copy()
    if limit is not None:
        ordered_targets = ordered_targets.head(limit)
        stale_keys = set(ordered_targets["entity_key"])

    refreshed_rows: list[dict[str, Any]] = []
    if not ordered_targets.empty:
        with ThreadPoolExecutor(max_workers=max(workers, 1)) as executor:
            future_map = {
                executor.submit(
                    fetch_single_metadata,
                    row.entity_key,
                    row.yf_symbol,
                    row.alt_yf_symbol,
                ): row.entity_key
                for row in ordered_targets.itertuples(index=False)
            }
            for future in as_completed(future_map):
                refreshed_rows.append(future.result())

    refreshed = pd.DataFrame(refreshed_rows)
    combined = pd.concat([cache.reset_index(drop=True), refreshed], ignore_index=True)
    if combined.empty:
        combined = pd.DataFrame(columns=load_metadata_cache(cache_path).columns)
    combined["metadata_refreshed_on"] = pd.to_datetime(combined["metadata_refreshed_on"], errors="coerce")
    combined = combined.sort_values("metadata_refreshed_on").drop_duplicates(
        subset=["entity_key"],
        keep="last",
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    combined.sort_values("entity_key").to_csv(cache_path, index=False)
    return combined, len(stale_keys)


def build_final_mapping(
    universe: pd.DataFrame,
    existing: pd.DataFrame,
    metadata_cache: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    existing = existing.copy()
    existing["pinned_classification_source"] = existing["classification_source"].where(
        existing["classification_source"].eq("manual")
    )
    existing["pinned_sector"] = existing["sector"].where(existing["classification_source"].eq("manual"))
    existing["pinned_industry"] = existing["industry"].where(existing["classification_source"].eq("manual"))
    existing["pinned_sub_category"] = existing["sub_category"].where(
        existing["classification_source"].eq("manual")
    )
    existing = existing.rename(
        columns={
            "company_name": "manual_company_name",
            "isin": "manual_isin",
            "sector": "existing_sector",
            "market_cap_cr": "manual_market_cap_cr",
            "industry": "existing_industry",
            "sub_category": "existing_sub_category",
            "yf_symbol": "manual_yf_symbol",
            "classification_source": "existing_classification_source",
        }
    )
    metadata = metadata_cache.rename(
        columns={
            "long_name": "meta_company_name",
            "market_cap_cr": "meta_market_cap_cr",
            "yahoo_industry": "meta_industry",
            "tradingview_sector": "meta_sector",
            "resolved_yf_symbol": "meta_yf_symbol",
            "classification_source": "meta_classification_source",
        }
    )

    combined = universe.merge(existing, on=["ticker", "exchange"], how="left")
    combined = combined.merge(
        metadata[
            [
                "entity_key",
                "meta_company_name",
                "meta_market_cap_cr",
                "meta_industry",
                "meta_sector",
                "meta_yf_symbol",
                "meta_classification_source",
            ]
        ],
        on="entity_key",
        how="left",
    )

    matching_meta_symbol = combined["meta_yf_symbol"].where(
        (
            combined["exchange"].eq("NSE")
            & combined["meta_yf_symbol"].fillna("").astype(str).str.endswith(".NS")
        )
        | (
            combined["exchange"].eq("BSE")
            & combined["meta_yf_symbol"].fillna("").astype(str).str.endswith(".BO")
        )
    )
    combined["yf_symbol"] = coalesce_series(
        combined["manual_yf_symbol"],
        matching_meta_symbol,
        combined["yf_symbol"],
    )
    combined["company_name"] = coalesce_series(
        combined["manual_company_name"],
        combined["company_name"],
        combined["meta_company_name"],
    ).map(normalize_optional_text)
    combined["isin"] = coalesce_series(
        combined["manual_isin"],
        combined["isin"],
    ).fillna("").astype(str).str.upper().str.strip()

    # Name-based sector classification: only applied when Yahoo metadata returned fallback.
    # This covers the common case where get_info() was rate-limited but the company name
    # already encodes the sector (e.g. "XYZ Bank Ltd" → Finance).
    is_yahoo_fallback = combined["meta_classification_source"].fillna("").eq("fallback")
    name_results = combined["company_name"].map(classify_by_company_name)
    name_sector = name_results.map(lambda r: r[0] if r else None).where(is_yahoo_fallback)
    name_source = name_results.map(lambda r: r[1] if r else None).where(is_yahoo_fallback)

    # Effective meta values: suppress when Yahoo gave only fallback Miscellaneous.
    effective_meta_sector = combined["meta_sector"].where(~is_yahoo_fallback)
    effective_meta_classification = combined["meta_classification_source"].where(~is_yahoo_fallback)

    combined["sector"] = coalesce_series(
        combined["pinned_sector"],
        effective_meta_sector,
        name_sector,
        combined["existing_sector"],
        pd.Series("Miscellaneous", index=combined.index),
    ).map(normalize_optional_text)
    combined["industry"] = coalesce_series(
        combined["pinned_industry"],
        combined["meta_industry"],
        combined["existing_industry"],
        pd.Series("Unclassified", index=combined.index),
    ).map(normalize_optional_text)
    combined.loc[combined["industry"].eq(""), "industry"] = "Unclassified"
    combined["sub_category"] = coalesce_series(
        combined["pinned_sub_category"],
        combined["industry"],
        combined["existing_sub_category"],
    ).map(normalize_optional_text)
    combined.loc[combined["sub_category"].eq(""), "sub_category"] = combined["industry"]
    combined["market_cap_cr"] = coalesce_series(
        combined["meta_market_cap_cr"],
        combined["manual_market_cap_cr"],
        pd.Series(0.0, index=combined.index),
    )
    combined["classification_source"] = coalesce_series(
        combined["pinned_classification_source"],
        effective_meta_classification,
        name_source,
        combined["existing_classification_source"],
        pd.Series("fallback", index=combined.index),
    ).map(normalize_optional_text)
    combined["market_cap_cr"] = pd.to_numeric(combined["market_cap_cr"], errors="coerce").fillna(0.0).round(2)

    # Remove non-equity entries that slipped through the BSE bhavcopy filter.
    # These are fund units/ETFs identified by ticker format (e.g. "08AGG") or company name.
    non_equity_mask = combined["ticker"].astype(str).str.match(NON_EQUITY_TICKER_PATTERN) | (
        combined["company_name"].str.contains(NON_EQUITY_NAME_PATTERN, na=False, regex=True)
    )
    non_equity_removed = int(non_equity_mask.sum())
    combined = combined[~non_equity_mask].copy()

    final = combined[FINAL_COLUMN_ORDER].sort_values(["exchange", "ticker"]).reset_index(drop=True)
    return final, non_equity_removed


def write_validated_mapping(
    mapping: pd.DataFrame,
    output_path: Path,
    backup_dir: Path,
    dry_run: bool,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(".tmp.csv")
    mapping.to_csv(temp_path, index=False)
    load_ticker_mapping(temp_path)

    if dry_run:
        return temp_path

    if output_path.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup_path = backup_dir / f"{output_path.stem}.{timestamp}{output_path.suffix}"
        shutil.copy2(output_path, backup_path)

    temp_path.replace(output_path)
    return output_path


def summarize_refresh(
    final_mapping: pd.DataFrame,
    existing: pd.DataFrame,
    stale_cache_rows: int,
    non_equity_removed: int,
    output_path: Path,
) -> RefreshSummary:
    previous_keys = set(zip(existing["ticker"], existing["exchange"], strict=False))
    current_keys = set(zip(final_mapping["ticker"], final_mapping["exchange"], strict=False))
    manual_rows = int(final_mapping["classification_source"].eq("manual").sum())
    name_keyword_rows = int(final_mapping["classification_source"].eq("name_keyword").sum())
    fallback_rows = int(final_mapping["classification_source"].eq("fallback").sum())
    auto_rows = int(len(final_mapping) - manual_rows - name_keyword_rows - fallback_rows)
    return RefreshSummary(
        row_count=len(final_mapping),
        unique_companies=final_mapping["isin"].replace("", pd.NA).dropna().nunique(),
        unique_sectors=final_mapping["sector"].nunique(),
        added_rows=len(current_keys - previous_keys),
        removed_rows=len(previous_keys - current_keys),
        manual_rows=manual_rows,
        auto_rows=auto_rows,
        name_keyword_rows=name_keyword_rows,
        fallback_rows=fallback_rows,
        non_equity_removed=non_equity_removed,
        stale_cache_rows=stale_cache_rows,
        output_path=output_path,
    )


def format_summary(summary: RefreshSummary) -> str:
    return "\n".join(
        [
            f"Rows: {summary.row_count}",
            f"Unique companies (by ISIN): {summary.unique_companies}",
            f"Sectors present: {summary.unique_sectors}",
            f"Added rows: {summary.added_rows}",
            f"Removed rows: {summary.removed_rows}",
            f"Non-equity entries removed: {summary.non_equity_removed}",
            f"Manual classifications preserved: {summary.manual_rows}",
            f"Yahoo metadata classifications: {summary.auto_rows}",
            f"Name-keyword classifications: {summary.name_keyword_rows}",
            f"Fallback classifications: {summary.fallback_rows}",
            f"Metadata targets refreshed: {summary.stale_cache_rows}",
            f"Output: {summary.output_path}",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refresh the project ticker mapping from official NSE/BSE sources plus Yahoo metadata.",
    )
    parser.add_argument("--mapping", default=str(DEFAULT_MAPPING_PATH), help="Output mapping CSV path.")
    parser.add_argument("--cache", default=str(DEFAULT_CACHE_PATH), help="Metadata cache CSV path.")
    parser.add_argument("--backup-dir", default=str(DEFAULT_BACKUP_DIR), help="Backup directory for replaced mapping files.")
    parser.add_argument("--stale-days", type=int, default=14, help="Refresh metadata older than this many days.")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent Yahoo metadata fetch workers.")
    parser.add_argument("--limit", type=int, help="Only refresh the first N metadata targets, useful for testing.")
    parser.add_argument("--force-refresh", action="store_true", help="Ignore cache freshness and refetch all metadata targets.")
    parser.add_argument("--skip-nse", action="store_true", help="Skip the NSE universe loader.")
    parser.add_argument("--skip-bse", action="store_true", help="Skip the BSE universe loader.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and write a temporary output without replacing the main mapping.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.mapping)
    cache_path = Path(args.cache)
    backup_dir = Path(args.backup_dir)
    existing = load_existing_mapping_for_refresh(output_path)
    universe = build_live_universe(include_nse=not args.skip_nse, include_bse=not args.skip_bse)
    metadata_cache, stale_cache_rows = refresh_metadata_cache(
        universe=universe,
        cache_path=cache_path,
        stale_days=args.stale_days,
        force_refresh=args.force_refresh,
        workers=args.workers,
        limit=args.limit,
    )
    final_mapping, non_equity_removed = build_final_mapping(universe, existing, metadata_cache)
    written_path = write_validated_mapping(final_mapping, output_path, backup_dir, args.dry_run)
    summary = summarize_refresh(final_mapping, existing, stale_cache_rows, non_equity_removed, written_path)
    print(format_summary(summary))


if __name__ == "__main__":
    main()
