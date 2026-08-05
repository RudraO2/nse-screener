# Project: Indian Stock Market Screener & Cycle Analyzer

## 1. Project Overview
A comprehensive stock screening and market analysis tool designed for the Indian Stock Market. The tool helps identify top-performing stocks based on specific quantitative criteria while taking the broader market cycle (money flow) into account. It blends fundamental market cycle theory with aggressive momentum trading criteria.

## 2. Core Philosophies & Trading Logic

### A. Howard Marks Market Cycle Analysis
*   **Broader Market Perspective:** The tool must identify where the overall market is in its cycle.
*   **Sector/Industry Money Flow:** It must identify which of the 20 TradingView sectors and 119 industry sub-categories are currently receiving money inflow and are in a favorable investment cycle. This is determined by analyzing the performance of the sector leaders.
*   **5-Part Cycle Labeling:** Every stock analyzed must be labeled with a 5-part market condition tag:
    1. Very Good
    2. Good
    3. Moderate
    4. Fair
    5. Bad (Poor)

### B. Mark Minervini Criteria (Toggleable)
*   The tool must include a screener to identify the best-performing stocks based on Mark Minervini's Trend Template criteria (e.g., price above 150-day & 200-day MA, 200-day MA trending up, price near 52-week highs, etc.).
*   **Toggle Feature:** The Minervini criteria must be toggleable (On/Off). When turned off, the tool defaults to the User's Personal Criteria.

### C. User's Personal Criteria
When Minervini is toggled OFF, the tool filters stocks based on:
*   **Market Cap Constraint:** Market Capitalization MUST be greater than INR 1,000 Crores.
*   **Technical Trend:** Chart must be clearly showing an upward trend.
*   **High Volume:** Stocks must be highly active/liquid (most active stocks based on TradingView data).
*   **Highs:** The stock must be at or near:
    *   52-Week Highs
    *   All-Time Highs (ATH)

## 3. Data Structure & Output Requirements
*   **Total Universe:** ~5,000 Indian Stocks.
*   **Categorization:** Stocks must be divided using the TradingView India structure:
    *   20 Main Sectors
    *   119 Industry Sub-categories
*   **Output Constraint:** For any given industry or category, the tool must ONLY return the **Top 10 performing stocks**. Bottom feeders must be excluded completely.

## 4. Technical Stack
*   **Guiding Constraint:** Entire project should run on free tools, free libraries, and free data sources/APIs only.
*   **Language:** Python 3.11+
*   **Primary Data Source/API:** `yfinance` for NSE/BSE historical OHLCV data and available quote metadata.
*   **Industry/Sub-category Source:** Local CSV mapping file (`tickers_mapping.csv`) maintained in-project with columns such as `ticker`, `exchange`, `sector`, `market_cap_cr`, `industry`, `sub_category`.
*   **Core Libraries:**
    *   `pandas` for tabular data processing and screening pipelines
    *   `pandas_ta` for technical indicators and trend calculations
    *   `yfinance` for free market data access
    *   `numpy` for numeric operations
    *   `python-dateutil` for date handling when needed
*   **Storage Format:** CSV-first local storage for mappings, cached downloads, and exported screening results.
*   **UI/Frontend (Initial):** CLI-first / script-first workflow to keep the stack free and simple during core engine development. A lightweight local UI can be added later only if it remains free.
*   **Architecture Direction:** Modular Python codebase with separate layers for data ingestion, mapping/enrichment, indicator engine, screening rules, cycle analysis, and reporting.
*   **Current Mapping Tooling (2026-04-17):**
    *   `python -m src.nse_screener.mapping` validates and summarizes the maintained mapping file.
    *   `python -m src.nse_screener.refresh_mapping` rebuilds `tickers_mapping.csv` from official NSE/BSE universe files, merges existing manual overrides, writes a backup before replacement, and persists a reusable metadata cache at `data/reference/company_metadata_cache.csv`.
    *   A company-name keyword classifier (`classify_by_company_name` in `refresh_mapping.py`) was added to infer TradingView sectors from company names with no network calls. This is applied as a fallback layer when Yahoo metadata is unavailable (rate-limited). It produces `classification_source = "name_keyword"` rows.
    *   The mapping now also filters out non-equity BSE entries (mutual fund units, ETFs) that slip through the bhavcopy series filter, using `NON_EQUITY_TICKER_PATTERN` (ticker regex) and `NON_EQUITY_NAME_PATTERN` (company name regex).
    *   Current state: **6,346 rows**, **4,383 unique tickers**, **20/20 sectors**, **115/119 industries**. Classification breakdown: manual=5, Yahoo industry_keyword=1,106, Yahoo sector_crosswalk=440, name_keyword=1,326, fallback=3,469 (54.7%).

## 5. Development Roadmap
1. Phase 1: Finalize free-only architecture, data-source strategy, and folder structure.
2. Phase 2: Build a reusable data fetcher for NSE/BSE tickers using `yfinance`, with batch download support and local metadata enrichment.
3. Phase 3: Create and validate the TradingView-aligned `tickers_mapping.csv` covering 20 sectors and 119 industry sub-categories.
4. Phase 4: Implement Howard Marks-inspired market cycle scoring and 5-part labeling logic at market, industry, and stock level.
5. Phase 5: Implement toggleable Mark Minervini Trend Template screening rules.
6. Phase 6: Implement personal criteria screening for market cap, liquidity, upward trend, 52-week highs, and ATH proximity.
7. Phase 7: Rank results and return only the top 10 stocks per industry/sub-category.
8. Phase 8: Add testing, validation, documentation, and deployment-ready workflows.

## 6. Progress Tracker (Codex Rule: Update this section continuously)
*   [x] Phase 1: Project Initialization & Tech Stack selection.
*   [x] Phase 2: Establish connection to Indian Stock Market Data API.
*   [ ] Phase 3: Build mapping for the 20 TradingView sectors and 119 industry sub-categories. (In Progress: 6,346 rows, 20/20 sectors, 115/119 industries. Name-keyword classifier added, 177 non-equity BSE entries removed. 3,469 fallback rows remain — mostly small/obscure BSE tickers where company name alone is ambiguous. Manual cleanup or re-running refresh after Yahoo rate limits recover will reduce these further.)
*   [ ] Phase 4: Implement Howard Marks Market Cycle logic & 5-part labeling.
*   [ ] Phase 5: Implement Mark Minervini screener with Toggle logic.
*   [ ] Phase 6: Implement Personal Criteria (1000cr+, Volume, 52w high, ATH, Upward trend).
*   [ ] Phase 7: Implement Top 10 sorting and output formatting.
*   [ ] Phase 8: Testing, refinement, and final deployment.

---
*Note to AI Agent (Codex): As per the master prompt, you are required to modify and update this document as the project evolves, marking phases as complete and adding technical details to section 4.*
