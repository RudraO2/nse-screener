"""NSE Screener — Streamlit dashboard UI.

Run:  streamlit run app.py
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

# Suppress yfinance delisted-ticker spam (HTTP 404, "possibly delisted" warnings).
logging.getLogger("yfinance").setLevel(logging.CRITICAL)
logging.getLogger("urllib3").setLevel(logging.ERROR)

ROOT = Path(__file__).parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from nse_screener.cycle_scorer import (
    CYCLE_LABELS,
    compute_signals,
    score_latest,
)
from nse_screener.data_fetcher import (
    DEFAULT_CACHE_MAX_AGE_HOURS,
    DEFAULT_OUTPUT_PATH,
    cache_age_hours,
    get_or_refresh_prices,
)
from nse_screener.mapping import DEFAULT_MAPPING_PATH, load_ticker_mapping
from nse_screener.minervini import apply_minervini, filter_minervini
from nse_screener.personal_filter import (
    PersonalFilterConfig,
    apply_personal_filter,
    filter_personal,
)
from nse_screener.ranker import rank_by_industry


# ---------------------------------------------------------------------------
# Page + theme
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="NSE Screener",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "NSE/BSE stock screener — Howard Marks cycle + Minervini + personal filter."},
)

CYCLE_COLORS = {
    "Very Good": "#16a34a",
    "Good":      "#65a30d",
    "Moderate":  "#eab308",
    "Fair":      "#ea580c",
    "Bad":       "#dc2626",
}

WATCHLIST_PATH = ROOT / "data" / "watchlist.json"

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.1rem; padding-bottom: 1.1rem; max-width: 1600px;}
      div[data-testid="stMetricValue"] {font-size: 1.55rem; font-weight: 700;}
      div[data-testid="stMetricLabel"] {color: #94a3b8; font-size: 0.82rem;}
      div[data-testid="stMetricDelta"] {font-size: 0.9rem;}
      .cycle-pill {
        display:inline-block; padding:2px 10px; border-radius:999px;
        color:#fff; font-size:11px; font-weight:700; letter-spacing:0.3px;
      }
      .kpi-card {
        background: linear-gradient(180deg,#111827 0%,#0b1220 100%);
        border: 1px solid #1f2937; border-radius: 12px;
        padding: 14px 18px; height: 100%;
      }
      .kpi-card h4 {color:#94a3b8; font-size:0.78rem; margin:0 0 6px 0;
                    text-transform:uppercase; letter-spacing:0.6px;}
      .kpi-card .val {color:#f3f4f6; font-size:1.7rem; font-weight:700; line-height:1.1;}
      .kpi-card .sub {color:#94a3b8; font-size:0.8rem; margin-top:4px;}
      div[data-testid="stTabs"] [data-baseweb="tab-list"] {
        gap: 6px; border-bottom: 1px solid #1f2937; padding-bottom: 2px;
      }
      div[data-testid="stTabs"] button[data-baseweb="tab"] {
        height: 46px !important; min-height: 46px !important;
        padding: 0 22px !important;
        background: #111827 !important;
        border-radius: 8px 8px 0 0 !important;
        border: 1px solid #1f2937 !important; border-bottom: none !important;
      }
      div[data-testid="stTabs"] button[data-baseweb="tab"] * {
        color: #e5e7eb !important;
        font-size: 15px !important; font-weight: 600 !important;
        opacity: 1 !important;
      }
      div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
        background: #1e293b !important;
        border-color: #334155 !important;
        box-shadow: inset 0 -3px 0 #60a5fa !important;
      }
      div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] * {
        color: #60a5fa !important;
      }
      div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
        background: #1e293b !important;
      }
      div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {display: none !important;}
      div[data-testid="stTabs"] [data-baseweb="tab-border"] {display: none !important;}
      section[data-testid="stSidebar"] {background: #0b1220; border-right: 1px solid #1f2937;}
      .stButton button {border-radius: 8px; font-weight: 600;}
      table tbody tr:hover {background: #111827 !important;}
      .small-muted {color:#64748b; font-size:0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def fmt_mcap(v: float | None) -> str:
    if v is None or pd.isna(v) or v == 0:
        return "—"
    if v >= 1_00_000:
        return f"₹{v/1_00_000:.2f} L Cr"
    if v >= 1_000:
        return f"₹{v:,.0f} Cr"
    return f"₹{v:.0f} Cr"


def fmt_pct(v: float | None, decimals: int = 1) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v*100:.{decimals}f}%"


def clean_none(v) -> str:
    if v is None or pd.isna(v) or str(v).lower() in ("none", "nan", ""):
        return "—"
    return str(v)


def cycle_pill(label: str) -> str:
    color = CYCLE_COLORS.get(label, "#475569")
    return f'<span class="cycle-pill" style="background:{color}">{label}</span>'


def load_watchlist() -> list[str]:
    if not WATCHLIST_PATH.exists():
        return []
    try:
        return json.loads(WATCHLIST_PATH.read_text())
    except Exception:
        return []


def save_watchlist(items: list[str]) -> None:
    WATCHLIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    WATCHLIST_PATH.write_text(json.dumps(sorted(set(items))))


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def load_mapping_cached(path: str) -> pd.DataFrame:
    return load_ticker_mapping(path)


@st.cache_data(show_spinner="Loading cached price history…")
def load_prices_from_cache(cache_path: str, _mtime: float) -> pd.DataFrame:
    p = Path(cache_path)
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p, parse_dates=["date"])


@st.cache_data(show_spinner="Computing technical signals…")
def compute_signals_cached(prices_key: float, _prices: pd.DataFrame) -> pd.DataFrame:
    return compute_signals(_prices)


@st.cache_data(show_spinner="Scoring cycle positions…")
def score_latest_cached(signals_key: float, _signals: pd.DataFrame) -> pd.DataFrame:
    scored = score_latest(_signals)
    if not _signals.empty:
        price_col = "adj_close" if "adj_close" in _signals.columns else "close"
        last_two = (
            _signals.sort_values(["ticker", "date"])
            .groupby("ticker")
            .tail(2)
            .sort_values(["ticker", "date"])
        )
        prev = (
            last_two.groupby("ticker")[price_col].first()
            .rename("prev_close").reset_index()
        )
        scored = scored.merge(prev, on="ticker", how="left")
        scored_price = scored["adj_close"] if "adj_close" in scored.columns else scored["close"]
        scored["day_pct"] = (scored_price - scored["prev_close"]) / scored["prev_close"]
    return scored


def refresh_prices(force: bool, period: str) -> tuple[pd.DataFrame, bool]:
    return get_or_refresh_prices(
        mapping_path=DEFAULT_MAPPING_PATH,
        cache_path=DEFAULT_OUTPUT_PATH,
        max_age_hours=DEFAULT_CACHE_MAX_AGE_HOURS,
        period=period,
        force_refresh=force,
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def render_sidebar(mapping: pd.DataFrame) -> dict:
    st.sidebar.title("📈 NSE Screener")
    st.sidebar.caption("Howard Marks · Minervini · Personal")

    age = cache_age_hours(DEFAULT_OUTPUT_PATH)
    if age is None:
        st.sidebar.warning("No price cache. Hit Refresh.")
    elif age < 6:
        st.sidebar.success(f"🟢 Cache {age:.1f}h — fresh")
    elif age < 24:
        st.sidebar.info(f"🟡 Cache {age:.1f}h")
    else:
        st.sidebar.warning(f"🔴 Cache {age:.1f}h — stale")

    refresh = st.sidebar.button(
        "↻ Refresh Prices", width="stretch",
        help="Re-download full universe from Yahoo Finance. Takes several minutes.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Data window")
    period = st.sidebar.selectbox(
        "History", ["3mo", "6mo", "1y", "2y", "5y", "max"], index=0,
        help="Price history span. Short windows (<1y) weaken SMA-200 / 52w / ATH signals. 'max' = true ATH.",
        label_visibility="collapsed",
    )
    if period in ("3mo", "6mo"):
        st.sidebar.caption(
            "⚠️ Short window — SMA-200 & 52w may be NaN. Use 1y+ for full cycle score."
        )

    st.sidebar.divider()
    st.sidebar.subheader("Filters")

    sectors = sorted(mapping["sector"].dropna().unique().tolist())
    sector_sel = st.sidebar.multiselect(
        "Sectors", sectors, default=[],
        help="Empty = all sectors.",
    )
    min_score = st.sidebar.slider(
        "Min cycle score", 1, 5, 3,
        help="5=Very Good, 4=Good, 3=Moderate, 2=Fair, 1=Bad. Composite of RSI + P/SMA200 + 52w pos + volume.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Strategy")
    minervini = st.sidebar.toggle(
        "Minervini Trend Template", value=False,
        help="Mark Minervini's 8-point trend template. Strict — passes only stage-2 uptrends.",
    )
    personal = st.sidebar.toggle(
        "Personal criteria", value=False,
        help="Min mcap + upward trend + near 52w/ATH + volume.",
    )

    with st.sidebar.expander("Personal thresholds", expanded=personal):
        min_mcap = st.number_input(
            "Min market cap (₹ Cr)", 0.0, 1_000_000.0, 1_000.0, 100.0,
            help="Default 1,000 Cr (mid+large caps).",
        )
        near_52w = st.slider(
            "Near 52w high ≥", 0.50, 1.00, 0.90, 0.01,
            help="Price / 52w-high ratio.",
        )
        near_ath = st.slider(
            "Near ATH ≥", 0.50, 1.00, 0.75, 0.01,
            help="Price / all-time-high ratio.",
        )
        min_vol = st.slider(
            "Min vol ratio", 0.5, 5.0, 1.0, 0.1,
            help="Today volume / 50-day avg.",
        )

    st.sidebar.divider()
    top_n = st.sidebar.slider("Top-N per industry", 3, 25, 10)

    st.sidebar.divider()
    st.sidebar.caption(f"🕐 {datetime.now().strftime('%d %b %Y · %H:%M')}")

    return dict(
        refresh=refresh, period=period,
        sectors=sector_sel, min_score=min_score,
        minervini=minervini, personal=personal,
        pf=PersonalFilterConfig(min_mcap, near_52w, near_ath, min_vol),
        top_n=top_n,
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_pipeline(cfg: dict, signals: pd.DataFrame, base_scored: pd.DataFrame) -> pd.DataFrame:
    if cfg["minervini"]:
        scored = apply_minervini(signals)
        scored = scored.merge(
            base_scored[["ticker", "cycle_score", "cycle_label", "sma_200_ratio", "day_pct", "prev_close"]],
            on="ticker", how="left",
        )
        scored = filter_minervini(scored)
    else:
        scored = base_scored.copy()

    if cfg["personal"]:
        scored = apply_personal_filter(scored, config=cfg["pf"])
        scored = filter_personal(scored)

    if cfg["sectors"]:
        scored = scored[scored["sector"].isin(cfg["sectors"])]

    scored = scored[scored["cycle_score"] >= cfg["min_score"]]
    return scored.sort_values(
        ["cycle_score", "day_pct"] if "day_pct" in scored.columns else ["cycle_score"],
        ascending=[False, False] if "day_pct" in scored.columns else [False],
    )


# ---------------------------------------------------------------------------
# Overview
# ---------------------------------------------------------------------------


def market_pulse_card(all_scored: pd.DataFrame) -> None:
    above_sma = (all_scored["sma_200_ratio"] > 1).mean() if "sma_200_ratio" in all_scored.columns else np.nan
    advancing = (all_scored["day_pct"] > 0).mean() if "day_pct" in all_scored.columns else np.nan
    very_good_pct = (all_scored["cycle_score"] == 5).mean()
    avg_score = all_scored["cycle_score"].mean()

    def pulse_color(v: float, flip: bool = False) -> str:
        if pd.isna(v):
            return "#64748b"
        score = 1 - v if flip else v
        if score >= 0.55:
            return "#16a34a"
        if score >= 0.40:
            return "#eab308"
        return "#dc2626"

    cards = [
        ("Breadth (>SMA200)", fmt_pct(above_sma), pulse_color(above_sma), "Market health"),
        ("Advancing today", fmt_pct(advancing), pulse_color(advancing), "% up day-over-day"),
        ("Very Good share", fmt_pct(very_good_pct), pulse_color(very_good_pct), "Elite cycle stocks"),
        ("Avg cycle", f"{avg_score:.2f}/5" if not pd.isna(avg_score) else "—",
         pulse_color((avg_score - 1) / 4 if not pd.isna(avg_score) else np.nan),
         "Universe-wide average"),
    ]
    cols = st.columns(4)
    for (title, val, color, sub), col in zip(cards, cols):
        col.markdown(
            f"""<div class="kpi-card" style="border-left:4px solid {color}">
            <h4>{title}</h4><div class="val">{val}</div>
            <div class="sub">{sub}</div></div>""",
            unsafe_allow_html=True,
        )


@st.cache_data(show_spinner=False)
def _build_dist_fig(labels_counts: tuple) -> go.Figure:
    dist = pd.DataFrame(labels_counts, columns=["label", "count"])
    fig = px.bar(
        dist, x="label", y="count", color="label",
        color_discrete_map=CYCLE_COLORS, text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=False, height=320, margin=dict(t=10, b=10),
                      xaxis_title="", yaxis_title="")
    return fig


@st.cache_data(show_spinner=False)
def _build_treemap_fig(sec_tuple: tuple) -> go.Figure:
    sec = pd.DataFrame(sec_tuple, columns=["sector", "count", "avg_score"])
    fig = px.treemap(
        sec, path=["sector"], values="count",
        color="avg_score", color_continuous_scale="RdYlGn",
        range_color=(1, 5), custom_data=["count", "avg_score"],
    )
    fig.update_traces(
        texttemplate="<b>%{label}</b><br>%{customdata[0]} stocks · %{customdata[1]:.2f}",
        hovertemplate="<b>%{label}</b><br>Stocks: %{customdata[0]}<br>Avg cycle: %{customdata[1]:.2f}<extra></extra>",
    )
    fig.update_layout(height=320, margin=dict(t=10, b=0, l=0, r=0),
                      coloraxis_showscale=False)
    return fig


@st.cache_data(show_spinner=False)
def _build_industry_fig(ind_tuple: tuple, group_col: str) -> go.Figure:
    ind = pd.DataFrame(ind_tuple, columns=[group_col, "count", "avg", "heat"])
    fig = px.bar(
        ind.sort_values("heat"),
        x="heat", y=group_col, orientation="h",
        color="avg", color_continuous_scale="RdYlGn", range_color=(1, 5),
        hover_data={"count": True, "avg": ":.2f", "heat": False},
    )
    fig.update_layout(height=380, margin=dict(t=10, b=10),
                      coloraxis_showscale=False,
                      xaxis_title="Heat score", yaxis_title="")
    return fig


@st.fragment
def render_overview(scored: pd.DataFrame, all_scored: pd.DataFrame) -> None:
    st.subheader("🌡 Market pulse")
    market_pulse_card(all_scored)

    st.divider()

    c1, c2, c3, c4 = st.columns(4)
    total = len(all_scored)
    passing = len(scored)
    very_good = int((scored["cycle_score"] == 5).sum())
    age = cache_age_hours(DEFAULT_OUTPUT_PATH)
    c1.metric("Universe", f"{total:,}", help="Total stocks scored")
    c2.metric("Passing filters", f"{passing:,}",
              delta=f"{passing/total*100:.1f}% of universe" if total else None,
              delta_color="off")
    c3.metric("Very Good", f"{very_good:,}", help="Cycle score = 5")
    c4.metric("Cache age", f"{age:.1f}h" if age else "—")

    st.divider()

    left, right = st.columns([0.45, 0.55])

    with left:
        st.subheader("Cycle score distribution")
        dist_series = (
            scored["cycle_label"].value_counts()
            .reindex(["Very Good", "Good", "Moderate", "Fair", "Bad"])
            .fillna(0)
        )
        fig = _build_dist_fig(tuple(dist_series.items()))
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("Sector treemap")
        st.caption("Size = stock count · color = avg cycle score")
        sec = (
            scored.groupby("sector")
            .agg(count=("ticker", "count"),
                 avg_score=("cycle_score", "mean"))
            .reset_index()
        )
        if sec.empty:
            st.info("No sector data.")
        else:
            fig = _build_treemap_fig(tuple(sec.itertuples(index=False, name=None)))
            st.plotly_chart(fig, width="stretch")

    st.divider()

    left, right = st.columns(2)
    with left:
        st.subheader("🏭 Hot industries")
        st.caption("Ranked by avg cycle × count (money-flow proxy)")
        group = "sub_category" if "sub_category" in scored.columns else "industry"
        ind = (
            scored[scored[group].notna()]
            .groupby(group)
            .agg(count=("ticker", "count"), avg=("cycle_score", "mean"))
            .reset_index()
        )
        ind = ind[ind["count"] >= 3]
        ind["heat"] = ind["avg"] * np.log1p(ind["count"])
        ind = ind.sort_values("heat", ascending=False).head(12)
        if ind.empty:
            st.info("Not enough data.")
        else:
            fig = _build_industry_fig(tuple(ind.itertuples(index=False, name=None)), group)
            st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("🚀 Today's movers (passing filters)")
        if "day_pct" not in scored.columns or scored["day_pct"].isna().all():
            st.info("No day-change data yet.")
        else:
            movers = scored.dropna(subset=["day_pct"]).nlargest(12, "day_pct")[
                ["ticker", "sector", "cycle_label", "day_pct"]
            ].copy()
            movers["day_pct"] = movers["day_pct"].apply(lambda v: f"{v*100:+.2f}%")
            movers["cycle_label"] = movers["cycle_label"].apply(cycle_pill)
            movers["sector"] = movers["sector"].apply(clean_none)
            movers.columns = ["Ticker", "Sector", "Cycle", "Day %"]
            st.write(movers.to_html(escape=False, index=False),
                     unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Top Picks
# ---------------------------------------------------------------------------


@st.fragment
def render_top_picks(scored: pd.DataFrame, top_n: int, watchlist: list[str]) -> None:
    if scored.empty:
        st.info("No data. Adjust filters.")
        return
    ranked = rank_by_industry(scored, top_n=top_n)
    if ranked.empty:
        st.info("Nothing passes filters.")
        return

    group_col = "sub_category" if "sub_category" in ranked.columns else "industry"
    ranked[group_col] = ranked[group_col].fillna("Unclassified")

    # Sort groups by avg cycle desc so top industries show first + auto-expand top 3.
    group_rank = (
        ranked.groupby(group_col)["cycle_score"]
        .mean().sort_values(ascending=False)
    )
    ordered_groups = group_rank.index.tolist()

    st.caption(f"Showing top {top_n} per industry · **{len(group_rank)} industries** · auto-expanded top 3")

    display_cols = [
        "industry_rank", "ticker", "sector", "cycle_label", "cycle_score",
        "day_pct", "rsi_14", "sma_200_ratio", "week52_position",
        "vol_ratio", "market_cap_cr",
    ]
    display_cols = [c for c in display_cols if c in ranked.columns]

    for i, group_label in enumerate(ordered_groups):
        grp = ranked[ranked[group_col] == group_label]
        avg = grp["cycle_score"].mean()
        n = len(grp)
        header = f"**{group_label}** — {n} picks · avg {avg:.2f}"
        with st.expander(header, expanded=(i < 3)):
            show = grp[display_cols].copy()
            show["in_watchlist"] = show["ticker"].isin(watchlist)
            st.dataframe(
                show,
                width="stretch", hide_index=True,
                column_config={
                    "industry_rank": st.column_config.NumberColumn("#", width="small"),
                    "ticker": st.column_config.TextColumn("Ticker", width="small"),
                    "sector": st.column_config.TextColumn("Sector"),
                    "cycle_label": st.column_config.TextColumn("Cycle"),
                    "cycle_score": st.column_config.ProgressColumn(
                        "Score", min_value=1, max_value=5, format="%d"),
                    "day_pct": st.column_config.NumberColumn(
                        "Day %", format="%.2f%%",
                        help="Today's % change"),
                    "week52_position": st.column_config.ProgressColumn(
                        "52w pos", min_value=0, max_value=1, format="%.2f"),
                    "market_cap_cr": st.column_config.NumberColumn("Mcap ₹Cr", format="%.0f"),
                    "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
                    "sma_200_ratio": st.column_config.NumberColumn("P/SMA200", format="%.2f"),
                    "vol_ratio": st.column_config.NumberColumn("Vol×", format="%.2f"),
                    "in_watchlist": st.column_config.CheckboxColumn("⭐", width="small", disabled=True),
                },
            )
            tickers_str = ", ".join(grp["ticker"].head(10).tolist())
            col_a, col_b = st.columns([0.7, 0.3])
            col_a.code(tickers_str, language=None)
            if col_b.button("⭐ Add all to watchlist", key=f"wl_{group_label}"):
                new_wl = sorted(set(watchlist) | set(grp["ticker"].tolist()))
                save_watchlist(new_wl)
                st.session_state["watchlist"] = new_wl
                st.rerun()

    st.divider()
    st.download_button(
        "⬇ Export top-N CSV",
        ranked[display_cols].to_csv(index=False).encode(),
        file_name=f"top_{top_n}_by_industry.csv", mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Screener table
# ---------------------------------------------------------------------------


@st.fragment
def render_screener(scored: pd.DataFrame, watchlist: list[str]) -> None:
    if scored.empty:
        st.info("No rows pass filters.")
        return

    c1, c2, c3, c4 = st.columns([0.40, 0.22, 0.22, 0.16])
    search = c1.text_input("🔍 Search ticker", placeholder="e.g. RELIANCE",
                           key="scr_search").strip().upper()
    rsi_range = c2.slider("RSI range", 0, 100, (0, 100), key="scr_rsi")
    mcap_min = c3.number_input("Min mcap ₹Cr", 0, 1_000_000, 0, step=500, key="scr_mcap")
    page_size = c4.selectbox("Rows / page", [100, 200, 500, 1000, "All"],
                             index=1, key="scr_page_size")

    view = scored
    if search:
        view = view[view["ticker"].str.upper().str.contains(search, na=False)]
    if "rsi_14" in view.columns:
        view = view[view["rsi_14"].between(rsi_range[0], rsi_range[1])]
    if "market_cap_cr" in view.columns and mcap_min > 0:
        view = view[view["market_cap_cr"] >= mcap_min]

    base_cols = [
        "ticker", "sector", "industry", "sub_category",
        "cycle_score", "cycle_label", "day_pct",
        "rsi_14", "sma_200_ratio", "week52_position", "vol_ratio", "market_cap_cr",
    ]
    extra = [c for c in ["mt_criteria_met", "rs_rank", "pf_criteria_met"] if c in view.columns]
    cols = [c for c in base_cols[:7] + extra + base_cols[7:] if c in view.columns]

    total_rows = len(view)
    if page_size == "All":
        page_view = view
        st.caption(f"**{total_rows:,}** rows / {len(scored):,} total (all shown)")
    else:
        total_pages = max(1, (total_rows + page_size - 1) // page_size)
        page = st.number_input(
            f"Page (1–{total_pages})", 1, total_pages, 1,
            key="scr_page", label_visibility="collapsed",
        )
        start = (page - 1) * page_size
        end = start + page_size
        page_view = view.iloc[start:end]
        st.caption(f"**{total_rows:,}** rows / {len(scored):,} total · "
                   f"page {page}/{total_pages} · showing {start+1}-{min(end, total_rows)}")

    display_df = page_view.copy()
    display_df["⭐"] = display_df["ticker"].isin(watchlist)

    st.dataframe(
        display_df[["⭐"] + cols], width="stretch", hide_index=True, height=620,
        column_config={
            "⭐": st.column_config.CheckboxColumn("⭐", width="small", disabled=True),
            "cycle_score": st.column_config.ProgressColumn(
                "Score", min_value=1, max_value=5, format="%d"),
            "day_pct": st.column_config.NumberColumn("Day %", format="%.2f%%"),
            "week52_position": st.column_config.ProgressColumn(
                "52w pos", min_value=0, max_value=1, format="%.2f"),
            "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
            "sma_200_ratio": st.column_config.NumberColumn("P/SMA200", format="%.2f"),
            "vol_ratio": st.column_config.NumberColumn("Vol×", format="%.2f"),
            "market_cap_cr": st.column_config.NumberColumn("Mcap ₹Cr", format="%.0f"),
        },
    )

    col_a, col_b = st.columns(2)
    col_a.download_button(
        "⬇ Filtered CSV (all pages)",
        view[cols].to_csv(index=False).encode(),
        file_name="screener_results.csv", mime="text/csv",
        key="scr_dl",
    )
    add_list = col_b.text_input("Add to watchlist (comma-sep)", key="wl_add_screener")
    if col_b.button("⭐ Add", key="wl_add_btn"):
        new_items = [t.strip().upper() for t in add_list.split(",") if t.strip()]
        save_watchlist(sorted(set(watchlist) | set(new_items)))
        st.session_state["watchlist"] = load_watchlist()
        st.rerun()


# ---------------------------------------------------------------------------
# Stock detail + compare
# ---------------------------------------------------------------------------


def _ticker_label(t: str, scored: pd.DataFrame) -> str:
    if scored.empty:
        return t
    row = scored[scored["ticker"] == t]
    if row.empty:
        return t
    r = row.iloc[0]
    sec = clean_none(r.get("sector", ""))
    lbl = clean_none(r.get("cycle_label", ""))
    return f"{t}  ·  {sec}  ·  {lbl}"


@st.fragment
def render_stock_detail(
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    scored: pd.DataFrame,
    watchlist: list[str],
) -> None:
    if prices.empty:
        st.info("No price data.")
        return

    tickers = sorted(prices["ticker"].dropna().unique().tolist())

    mode = st.radio("Mode", ["Single", "Compare"], horizontal=True, label_visibility="collapsed")

    if mode == "Single":
        render_single(tickers, prices, signals, scored, watchlist)
    else:
        render_compare(tickers, prices, scored)


def render_single(
    tickers: list[str],
    prices: pd.DataFrame,
    signals: pd.DataFrame,
    scored: pd.DataFrame,
    watchlist: list[str],
) -> None:
    default_idx = 0
    if watchlist and watchlist[0] in tickers:
        default_idx = tickers.index(watchlist[0])
    elif not scored.empty:
        top_t = scored.iloc[0]["ticker"]
        if top_t in tickers:
            default_idx = tickers.index(top_t)

    col_pick, col_wl = st.columns([0.75, 0.25])
    t = col_pick.selectbox(
        "Ticker", tickers, index=default_idx,
        format_func=lambda x: _ticker_label(x, scored),
    )
    in_wl = t in watchlist
    if col_wl.button("⭐ Remove from watchlist" if in_wl else "⭐ Add to watchlist",
                     width="stretch"):
        wl = set(watchlist)
        if in_wl:
            wl.discard(t)
        else:
            wl.add(t)
        save_watchlist(sorted(wl))
        st.session_state["watchlist"] = sorted(wl)
        st.rerun()

    sig = signals[signals["ticker"] == t].sort_values("date").copy()
    if sig.empty:
        st.warning("No rows.")
        return

    price_col = "adj_close" if "adj_close" in sig.columns else "close"
    meta = scored[scored["ticker"] == t].iloc[0].to_dict() if t in scored["ticker"].values else {}

    last_price = sig[price_col].iloc[-1]
    prev_price = sig[price_col].iloc[-2] if len(sig) >= 2 else last_price
    day_chg = (last_price - prev_price) / prev_price if prev_price else 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Price", f"₹{last_price:,.2f}",
              delta=f"{day_chg*100:+.2f}%" if prev_price else None)
    m2.metric("Cycle", clean_none(meta.get("cycle_label", "—")))
    m3.metric("RSI(14)",
              f"{meta.get('rsi_14', float('nan')):.1f}" if meta else "—")
    m4.metric("52w pos",
              fmt_pct(meta.get("week52_position", np.nan), 0) if meta else "—")
    m5.metric("Mcap", fmt_mcap(meta.get("market_cap_cr")))

    if meta:
        st.markdown(
            f"<span class='small-muted'>Sector:</span> **{clean_none(meta.get('sector'))}** &nbsp;·&nbsp; "
            f"<span class='small-muted'>Industry:</span> **{clean_none(meta.get('industry'))}** &nbsp;·&nbsp; "
            f"{cycle_pill(clean_none(meta.get('cycle_label', '—')))}",
            unsafe_allow_html=True,
        )

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.6, 0.18, 0.22],
        subplot_titles=("Price + SMAs", "Volume", "RSI(14)"),
    )
    fig.add_trace(go.Candlestick(
        x=sig["date"], open=sig["open"], high=sig["high"],
        low=sig["low"], close=sig["close"], name="OHLC", showlegend=False,
    ), row=1, col=1)
    for ma, color in [("sma_50", "#3b82f6"), ("sma_150", "#a855f7"), ("sma_200", "#f97316")]:
        if ma in sig.columns:
            fig.add_trace(go.Scatter(
                x=sig["date"], y=sig[ma], name=ma.upper().replace("_", " "),
                line=dict(width=1.4, color=color),
            ), row=1, col=1)
    if "week52_high" in sig.columns:
        fig.add_hline(y=sig["week52_high"].iloc[-1], line_dash="dot",
                      line_color="#64748b", row=1, col=1,
                      annotation_text="52w high", annotation_position="right")
    fig.add_trace(go.Bar(
        x=sig["date"], y=sig["volume"], name="Volume",
        marker_color="#475569", showlegend=False,
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=sig["date"], y=sig["rsi_14"], name="RSI(14)",
        line=dict(color="#eab308", width=1.4), showlegend=False,
    ), row=3, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", row=3, col=1)
    fig.update_layout(
        height=720, margin=dict(t=40, b=20),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, width="stretch")


def render_compare(tickers: list[str], prices: pd.DataFrame, scored: pd.DataFrame) -> None:
    sel = st.multiselect(
        "Pick 2–4 tickers", tickers, max_selections=4,
        format_func=lambda x: _ticker_label(x, scored),
    )
    if len(sel) < 2:
        st.info("Select at least 2 tickers to compare.")
        return

    window = st.radio("Window", ["3mo", "6mo", "1y", "2y", "All"], horizontal=True, index=2)
    window_days = {"3mo": 63, "6mo": 126, "1y": 252, "2y": 504, "All": None}[window]

    fig = go.Figure()
    colors = ["#60a5fa", "#f472b6", "#34d399", "#fbbf24"]
    price_col = "adj_close" if "adj_close" in prices.columns else "close"

    for t, color in zip(sel, colors):
        df = prices[prices["ticker"] == t].sort_values("date")
        if window_days:
            df = df.tail(window_days)
        if df.empty:
            continue
        base = df[price_col].iloc[0]
        pct = (df[price_col] / base - 1) * 100
        fig.add_trace(go.Scatter(
            x=df["date"], y=pct, name=t,
            line=dict(width=2, color=color),
            hovertemplate=f"<b>{t}</b><br>%{{x|%d %b %Y}}<br>%{{y:.2f}}%<extra></extra>",
        ))

    fig.update_layout(
        height=500, margin=dict(t=20, b=20),
        yaxis_title="% return from start",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#64748b")
    st.plotly_chart(fig, width="stretch")

    # Side-by-side metrics
    meta_rows = []
    for t in sel:
        if t not in scored["ticker"].values:
            continue
        r = scored[scored["ticker"] == t].iloc[0]
        meta_rows.append({
            "Ticker": t,
            "Cycle": r.get("cycle_label", "—"),
            "Score": int(r.get("cycle_score", 0)) if not pd.isna(r.get("cycle_score", np.nan)) else "—",
            "Day %": f"{r.get('day_pct', 0)*100:+.2f}%" if not pd.isna(r.get("day_pct", np.nan)) else "—",
            "RSI": f"{r.get('rsi_14', np.nan):.1f}" if not pd.isna(r.get("rsi_14", np.nan)) else "—",
            "P/SMA200": f"{r.get('sma_200_ratio', np.nan):.2f}" if not pd.isna(r.get("sma_200_ratio", np.nan)) else "—",
            "52w pos": fmt_pct(r.get("week52_position"), 0),
            "Mcap": fmt_mcap(r.get("market_cap_cr")),
        })
    if meta_rows:
        st.dataframe(pd.DataFrame(meta_rows), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Watchlist
# ---------------------------------------------------------------------------


@st.fragment
def render_watchlist(scored: pd.DataFrame, watchlist: list[str]) -> None:
    st.subheader("⭐ Watchlist")
    if not watchlist:
        st.info("Empty. Add tickers from Stock Detail, Top Picks, or Screener tab.")
        return

    view = scored[scored["ticker"].isin(watchlist)].copy()
    missing = sorted(set(watchlist) - set(view["ticker"].tolist()))

    if not view.empty:
        cols = [
            "ticker", "sector", "industry", "cycle_label", "cycle_score",
            "day_pct", "rsi_14", "sma_200_ratio", "week52_position",
            "vol_ratio", "market_cap_cr",
        ]
        cols = [c for c in cols if c in view.columns]
        st.dataframe(
            view[cols], width="stretch", hide_index=True,
            column_config={
                "cycle_score": st.column_config.ProgressColumn(
                    "Score", min_value=1, max_value=5, format="%d"),
                "day_pct": st.column_config.NumberColumn("Day %", format="%.2f%%"),
                "week52_position": st.column_config.ProgressColumn(
                    "52w pos", min_value=0, max_value=1, format="%.2f"),
                "rsi_14": st.column_config.NumberColumn("RSI", format="%.1f"),
                "sma_200_ratio": st.column_config.NumberColumn("P/SMA200", format="%.2f"),
                "vol_ratio": st.column_config.NumberColumn("Vol×", format="%.2f"),
                "market_cap_cr": st.column_config.NumberColumn("Mcap ₹Cr", format="%.0f"),
            },
        )

    if missing:
        st.caption(f"Not in current scored set ({len(missing)}): {', '.join(missing)}")

    st.divider()
    col_a, col_b = st.columns([0.7, 0.3])
    remove = col_a.multiselect("Remove tickers", watchlist)
    if col_b.button("🗑 Remove selected", width="stretch", disabled=not remove):
        new_wl = [t for t in watchlist if t not in remove]
        save_watchlist(new_wl)
        st.session_state["watchlist"] = new_wl
        st.rerun()

    st.download_button(
        "⬇ Export watchlist",
        "\n".join(watchlist).encode(),
        file_name="watchlist.txt", mime="text/plain",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    mapping = load_mapping_cached(str(DEFAULT_MAPPING_PATH))
    cfg = render_sidebar(mapping)

    if "watchlist" not in st.session_state:
        st.session_state["watchlist"] = load_watchlist()
    watchlist = st.session_state["watchlist"]

    if cfg["refresh"]:
        with st.spinner("Downloading prices from Yahoo Finance… (may take several minutes)"):
            prices, _ = refresh_prices(force=True, period=cfg["period"])
            load_prices_from_cache.clear()
            compute_signals_cached.clear()
            score_latest_cached.clear()
        st.success(f"Refreshed. {prices['ticker'].nunique()} stocks, {len(prices):,} rows.")
        st.session_state["prices_mtime"] = DEFAULT_OUTPUT_PATH.stat().st_mtime if DEFAULT_OUTPUT_PATH.exists() else 0

    mtime = DEFAULT_OUTPUT_PATH.stat().st_mtime if DEFAULT_OUTPUT_PATH.exists() else 0
    prices = load_prices_from_cache(str(DEFAULT_OUTPUT_PATH), mtime)

    if prices.empty:
        st.title("📈 NSE Screener")
        st.info("No price cache found. Click **↻ Refresh Prices** in sidebar to download the ~4,300-stock universe.")
        return

    signals = compute_signals_cached(mtime, prices)
    all_scored = score_latest_cached(mtime, signals)
    scored = run_pipeline(cfg, signals, all_scored)

    tabs = st.tabs(["Overview", "Top Picks", "Screener", "Stock Detail", f"Watchlist ({len(watchlist)})"])
    with tabs[0]:
        render_overview(scored, all_scored)
    with tabs[1]:
        render_top_picks(scored, cfg["top_n"], watchlist)
    with tabs[2]:
        render_screener(scored, watchlist)
    with tabs[3]:
        render_stock_detail(prices, signals, scored, watchlist)
    with tabs[4]:
        render_watchlist(all_scored, watchlist)


if __name__ == "__main__":
    main()
