"""
Dashboard & Scanner Kripto + XAUUSDT bergaya TradingView (Streamlit + Plotly)
Sumber data: Publik Read-Only REST API (tanpa API key) dengan fallback ramah Cloud (US) & Lokal:
- Kripto: data-api.binance.vision -> Binance Spot -> KuCoin -> Coinbase Exchange
- XAUUSDT: Yahoo Finance (GC=F / XAUUSD=X) -> data-api.binance.vision (PAXGUSDT) -> Binance Futures -> Bybit
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# KONFIGURASI HALAMAN & GAYA DARK ALA TRADINGVIEW (HIGH-CONTRAST)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Crypto & XAUUSDT Scanner",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

TV_BG = "#131722"
TV_PANEL = "#1e222d"
TV_INPUT = "#262b38"
TV_BORDER = "#2f3545"
TV_TEXT = "#e5e9f0"
TV_MUTED = "#9aa0ac"
TV_GREEN = "#26a69a"
TV_RED = "#ef5350"
TV_BLUE = "#2962ff"
TV_YELLOW = "#f7b500"
TV_ORANGE = "#ff9800"

st.markdown(
    f"""
    <style>
        .stApp, [data-testid="stHeader"], [data-testid="stAppViewContainer"] {{
            background-color: {TV_BG} !important;
            color: {TV_TEXT} !important;
        }}
        section[data-testid="stSidebar"] {{
            background-color: {TV_PANEL} !important;
            border-right: 1px solid {TV_BORDER};
        }}
        section[data-testid="stSidebar"] * {{
            color: {TV_TEXT} !important;
        }}
        section[data-testid="stSidebar"] textarea,
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {TV_INPUT} !important;
            color: {TV_TEXT} !important;
            border-color: {TV_BORDER} !important;
        }}
        section[data-testid="stSidebar"] button {{
            background-color: {TV_BLUE} !important;
            color: #ffffff !important;
            border: none !important;
        }}
        section[data-testid="stSidebar"] button:hover {{
            background-color: #1e53e5 !important;
        }}
        /* Main area text & inputs */
        h1, h2, h3, h4, p, span, label, div[data-testid="stMarkdownContainer"] {{
            color: {TV_TEXT};
        }}
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stNumberInput"] input {{
            background-color: {TV_INPUT} !important;
            color: {TV_TEXT} !important;
            border-color: {TV_BORDER} !important;
        }}
        div[data-testid="stExpander"] {{
            background-color: {TV_PANEL} !important;
            border: 1px solid {TV_BORDER} !important;
            border-radius: 8px;
        }}
        div[data-testid="stMetric"] {{
            background-color: {TV_PANEL} !important;
            border: 1px solid {TV_BORDER} !important;
            border-radius: 8px;
            padding: 10px 14px;
        }}
        div[data-testid="stMetricLabel"] {{
            color: {TV_MUTED} !important;
            font-size: 0.78rem !important;
        }}
        div[data-testid="stMetricValue"] {{
            color: {TV_TEXT} !important;
            font-size: 1.18rem !important;
        }}
        div[data-testid="stAlert"] {{
            background-color: {TV_PANEL} !important;
            color: {TV_TEXT} !important;
            border: 1px solid {TV_BORDER} !important;
        }}
        .regime-banner {{
            padding: 10px 16px;
            border-radius: 8px;
            border: 1px solid {TV_BORDER};
            margin-bottom: 12px;
            font-weight: 600;
            font-size: 0.92rem;
        }}
        .regime-on {{
            background-color: rgba(38, 166, 154, 0.16);
            border-color: {TV_GREEN};
            color: #6ee7d8 !important;
        }}
        .regime-off {{
            background-color: rgba(239, 83, 80, 0.16);
            border-color: {TV_RED};
            color: #fca5a5 !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

DEFAULT_WATCHLIST = [
    "XAUUSDT",
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "DOGEUSDT",
    "SUIUSDT",
    "LINKUSDT",
    "AVAXUSDT",
    "NEARUSDT",
]

BYBIT_INTERVAL_MAP = {"15m": "15", "1h": "60", "4h": "240", "1d": "D", "1w": "W"}
KUCOIN_INTERVAL_MAP = {"15m": "15min", "1h": "1hour", "4h": "4hour", "1d": "1day", "1w": "1week"}
COINBASE_GRAN_MAP = {"15m": 900, "1h": 3600, "4h": 21600, "1d": 86400, "1w": 86400}
YF_INTERVAL_MAP = {
    "15m": ("15m", "1mo"),
    "1h": ("60m", "3mo"),
    "4h": ("60m", "6mo"),  # di-resample ke 4H
    "1d": ("1d", "2y"),
    "1w": ("1wk", "5y"),
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}


# ---------------------------------------------------------------------------
# FUNGSI FORMAT ANGKA & DATA FETCHER (RAMAH STREAMLIT CLOUD / US IP)
# ---------------------------------------------------------------------------
def fmt_price(val: float) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "-"
    abs_val = abs(val)
    if abs_val >= 1000:
        return f"{val:,.2f}"
    if abs_val >= 1:
        return f"{val:,.4f}".rstrip("0").rstrip(".")
    if abs_val >= 0.01:
        return f"{val:.5f}"
    return f"{val:.8f}"


def _parse_binance_klines(raw: list) -> pd.DataFrame:
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_vol", "trades", "taker_base", "taker_quote", "ignore",
    ]
    df = pd.DataFrame(raw, columns=cols)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.tz_convert("Asia/Jakarta")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _fetch_binance_vision(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Mirror data publik resmi Binance (tidak memblokir IP US/Streamlit Cloud)."""
    url = "https://data-api.binance.vision/api/v3/klines"
    r = requests.get(
        url,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    return _parse_binance_klines(r.json())


def _fetch_binance_spot(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    url = "https://api.binance.com/api/v3/klines"
    r = requests.get(
        url,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    return _parse_binance_klines(r.json())


def _fetch_binance_futures(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    url = "https://fapi.binance.com/fapi/v1/klines"
    r = requests.get(
        url,
        params={"symbol": symbol, "interval": interval, "limit": limit},
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    return _parse_binance_klines(r.json())


def _fetch_bybit_linear(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    url = "https://api.bybit.com/v5/market/kline"
    r = requests.get(
        url,
        params={
            "category": "linear",
            "symbol": symbol,
            "interval": BYBIT_INTERVAL_MAP[interval],
            "limit": min(limit, 200),
        },
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    payload = r.json()
    if payload.get("retCode") != 0 or not payload.get("result", {}).get("list"):
        raise ValueError(f"Bybit kosong untuk {symbol}")
    rows = payload["result"]["list"]
    rows.reverse()
    df = pd.DataFrame(rows, columns=["open_time", "open", "high", "low", "close", "volume", "turnover"])
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True).dt.tz_convert("Asia/Jakarta")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _fetch_kucoin(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    base = symbol.replace("USDT", "")
    pair = f"{base}-USDT"
    url = "https://api.kucoin.com/api/v1/market/candles"
    r = requests.get(
        url,
        params={"type": KUCOIN_INTERVAL_MAP[interval], "symbol": pair},
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    payload = r.json()
    if payload.get("code") != "200000" or not payload.get("data"):
        raise ValueError(f"KuCoin kosong untuk {pair}")
    rows = payload["data"][:limit]
    rows.reverse()
    df = pd.DataFrame(rows, columns=["open_time", "open", "close", "high", "low", "volume", "turnover"])
    df["timestamp"] = pd.to_datetime(df["open_time"].astype("int64"), unit="s", utc=True).dt.tz_convert("Asia/Jakarta")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _fetch_coinbase(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    base = symbol.replace("USDT", "")
    product = f"{base}-USD"
    gran = COINBASE_GRAN_MAP[interval]
    url = f"https://api.exchange.coinbase.com/products/{product}/candles"
    r = requests.get(url, params={"granularity": gran}, headers=HEADERS, timeout=10)
    r.raise_for_status()
    rows = r.json()
    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError(f"Coinbase kosong untuk {product}")
    rows = rows[:limit]
    rows.reverse()
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_convert("Asia/Jakarta")
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = df[c].astype(float)
    if interval == "1w":
        df = df.set_index("timestamp").resample("1W").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna().reset_index()
    return df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _fetch_yahoo_gold(ticker: str, interval: str, limit: int) -> pd.DataFrame:
    yf_interval, yf_range = YF_INTERVAL_MAP[interval]
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    r = requests.get(
        url,
        params={"interval": yf_interval, "range": yf_range},
        headers=HEADERS,
        timeout=10,
    )
    r.raise_for_status()
    data = r.json()
    result = data.get("chart", {}).get("result")
    if not result:
        raise ValueError(f"Yahoo Finance kosong untuk {ticker}")
    node = result[0]
    ts = node.get("timestamp", [])
    quote = node.get("indicators", {}).get("quote", [{}])[0]
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Jakarta"),
            "open": quote.get("open", []),
            "high": quote.get("high", []),
            "low": quote.get("low", []),
            "close": quote.get("close", []),
            "volume": quote.get("volume", []),
        }
    ).dropna(subset=["open", "high", "low", "close"])
    df["volume"] = df["volume"].fillna(0.0).astype(float)
    if interval == "4h":
        df = (
            df.set_index("timestamp")
            .resample("4h")
            .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
            .dropna(subset=["open", "high", "low", "close"])
            .reset_index()
        )
    return df.tail(limit).reset_index(drop=True)


@st.cache_data(ttl=30, show_spinner=False)
def fetch_ohlcv(symbol: str, interval: str, limit: int = 200) -> Tuple[Optional[pd.DataFrame], str, Optional[str]]:
    """Ambil data OHLCV dengan rantai fallback yang ramah Streamlit Cloud (US) & Lokal."""
    sym = symbol.strip().upper().replace("/", "")
    errors: List[str] = []

    if sym == "XAUUSDT":
        attempts = [
            ("Binance Vision (PAXG)", lambda: _fetch_binance_vision("PAXGUSDT", interval, limit)),
            ("Yahoo Gold (GC=F)", lambda: _fetch_yahoo_gold("GC=F", interval, limit)),
            ("Binance Futures", lambda: _fetch_binance_futures("XAUUSDT", interval, limit)),
            ("Bybit Linear", lambda: _fetch_bybit_linear("XAUUSDT", interval, limit)),
            ("Binance Spot (PAXG)", lambda: _fetch_binance_spot("PAXGUSDT", interval, limit)),
        ]
    else:
        attempts = [
            ("Binance Vision", lambda: _fetch_binance_vision(sym, interval, limit)),
            ("KuCoin Spot", lambda: _fetch_kucoin(sym, interval, limit)),
            ("Coinbase USD", lambda: _fetch_coinbase(sym, interval, limit)),
            ("Binance Spot", lambda: _fetch_binance_spot(sym, interval, limit)),
            ("Binance Futures", lambda: _fetch_binance_futures(sym, interval, limit)),
        ]

    for source_name, fn in attempts:
        try:
            df = fn()
            if df is not None and len(df) >= 30:
                return df, source_name, None
            errors.append(f"{source_name}: data terlalu sedikit")
        except Exception as exc:
            errors.append(f"{source_name}: {str(exc)[:100]}")

    return None, "Gagal", " | ".join(errors)


# ---------------------------------------------------------------------------
# INDIKATOR TEKNIKAL & DETEKSI SINYAL (ANTI-FOMO)
# ---------------------------------------------------------------------------
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["close"]
    high = out["high"]
    low = out["low"]

    out["ema10"] = close.ewm(span=10, adjust=False).mean()
    out["ema20"] = close.ewm(span=20, adjust=False).mean()
    out["ema50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out["rsi14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    out["support20"] = low.rolling(20, min_periods=10).min()
    out["resistance20"] = high.rolling(20, min_periods=10).max()
    return out


def analyze_symbol(
    symbol: str, interval: str, limit: int, max_atr_dist: float, max_rsi: float
) -> Tuple[Optional[Dict], Optional[str]]:
    df, source, err = fetch_ohlcv(symbol, interval, limit)
    if df is None or err is not None:
        return None, err

    df = add_indicators(df)
    curr = df.iloc[-1]
    prev = df.iloc[-2]
    closed = df.iloc[-2]
    prev_closed = df.iloc[-3]

    price = float(curr["close"])
    candle_chg = ((float(curr["close"]) - float(prev["close"])) / float(prev["close"])) * 100.0
    ema10 = float(curr["ema10"])
    ema20 = float(curr["ema20"])
    ema50 = float(curr["ema50"])
    rsi = float(curr["rsi14"])
    atr = float(curr["atr14"]) if not pd.isna(curr["atr14"]) and curr["atr14"] > 0 else price * 0.01
    atr_pct = (atr / price) * 100.0

    recent_window = df.iloc[-22:-2]
    support = float(recent_window["low"].min())
    resistance = float(recent_window["high"].max())

    dist_ema20_atr = (price - ema20) / atr if atr > 0 else 0.0
    room_to_res_pct = ((resistance - price) / price) * 100.0 if price > 0 else 0.0

    if price > ema20 and ema20 > ema50:
        trend = "Bullish"
    elif price < ema20 and ema20 < ema50:
        trend = "Bearish"
    else:
        trend = "Sideways"

    body = abs(float(closed["close"]) - float(closed["open"]))
    c_range = max(float(closed["high"]) - float(closed["low"]), 1e-12)
    lower_wick = min(float(closed["open"]), float(closed["close"])) - float(closed["low"])

    signals: List[str] = []
    if lower_wick >= 2.0 * max(body, c_range * 0.1) and (float(closed["low"]) - support) / max(atr, 1e-12) <= 1.2:
        signals.append("Hammer Rejection")
    if (
        float(prev_closed["close"]) < float(prev_closed["open"])
        and float(closed["close"]) > float(closed["open"])
        and float(closed["close"]) >= float(prev_closed["open"])
        and float(closed["open"]) <= float(prev_closed["close"])
    ):
        signals.append("Bullish Engulfing")
    if float(prev_closed["close"]) <= float(prev_closed["ema10"]) and float(closed["close"]) > float(closed["ema10"]):
        signals.append("EMA10 Breakout")
    if abs(dist_ema20_atr) <= 0.6 and ema20 >= ema50:
        signals.append("Pullback EMA20")

    is_extended = dist_ema20_atr > max_atr_dist
    is_overbought = rsi >= max_rsi
    if is_extended:
        fomo_status = f"EXTENDED (>{max_atr_dist:.1f}x ATR)"
    elif is_overbought:
        fomo_status = f"PUCUK (RSI≥{max_rsi:.0f})"
    else:
        fomo_status = "AMAN"

    signal_text = ", ".join(signals) if signals else "Netral"
    has_valid_signal = bool(signals) and fomo_status == "AMAN"

    return {
        "symbol": symbol.upper(),
        "source": source,
        "df": df,
        "price": price,
        "candle_chg": candle_chg,
        "rsi": rsi,
        "atr": atr,
        "atr_pct": atr_pct,
        "ema10": ema10,
        "ema20": ema20,
        "ema50": ema50,
        "support": support,
        "resistance": resistance,
        "dist_ema20_atr": dist_ema20_atr,
        "room_to_res_pct": room_to_res_pct,
        "trend": trend,
        "signal": signal_text,
        "fomo_status": fomo_status,
        "has_valid_signal": has_valid_signal,
    }, None


def get_btc_regime() -> Tuple[str, bool, Optional[str]]:
    df, source, err = fetch_ohlcv("BTCUSDT", "4h", 100)
    if df is None or err is not None:
        return "Data BTC 4H tidak tersedia", False, err
    df = add_indicators(df)
    last = df.iloc[-1]
    btc_price = float(last["close"])
    btc_ema20 = float(last["ema20"])
    is_risk_on = btc_price >= btc_ema20
    label = (
        f"BTC 4H REGIME: RISK-ON  |  BTC {fmt_price(btc_price)} ≥ EMA20 {fmt_price(btc_ema20)} ({source})"
        if is_risk_on
        else f"BTC 4H REGIME: DEFENSIVE (Waspada Counter-Trend)  |  BTC {fmt_price(btc_price)} < EMA20 {fmt_price(btc_ema20)} ({source})"
    )
    return label, is_risk_on, None


# ---------------------------------------------------------------------------
# PEMBUAT CHART ALA TRADINGVIEW (PLOTLY)
# ---------------------------------------------------------------------------
def build_tv_chart(
    info: Dict,
    show_ema: bool = True,
    show_sr: bool = True,
    trade_levels: Optional[Dict[str, float]] = None,
    max_rsi: float = 68.0,
) -> go.Figure:
    df = info["df"]
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.62, 0.16, 0.22],
    )

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"],
            open=df["open"],
            high=df["high"],
            low=df["low"],
            close=df["close"],
            name=info["symbol"],
            increasing_line_color=TV_GREEN,
            increasing_fillcolor=TV_GREEN,
            decreasing_line_color=TV_RED,
            decreasing_fillcolor=TV_RED,
        ),
        row=1,
        col=1,
    )

    if show_ema:
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["ema10"], mode="lines", name="EMA 10", line=dict(color=TV_YELLOW, width=1.3)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["ema20"], mode="lines", name="EMA 20", line=dict(color=TV_BLUE, width=1.5)),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["ema50"], mode="lines", name="EMA 50", line=dict(color=TV_ORANGE, width=1.5)),
            row=1, col=1,
        )

    if show_sr:
        fig.add_hline(
            y=info["support"], line_dash="dash", line_color=TV_GREEN, line_width=1,
            annotation_text=f"Support {fmt_price(info['support'])}", annotation_position="bottom left",
            annotation_font_color=TV_GREEN, row=1, col=1,
        )
        fig.add_hline(
            y=info["resistance"], line_dash="dash", line_color=TV_RED, line_width=1,
            annotation_text=f"Resistance {fmt_price(info['resistance'])}", annotation_position="top left",
            annotation_font_color=TV_RED, row=1, col=1,
        )

    if trade_levels:
        fig.add_hline(
            y=trade_levels["sl"], line_dash="dot", line_color="#ff5252", line_width=1.2,
            annotation_text=f"SL {fmt_price(trade_levels['sl'])}", annotation_position="bottom right",
            annotation_font_color="#ff5252", row=1, col=1,
        )
        fig.add_hline(
            y=trade_levels["tp1"], line_dash="dot", line_color="#4dd0e1", line_width=1.2,
            annotation_text=f"TP1 {fmt_price(trade_levels['tp1'])}", annotation_position="top right",
            annotation_font_color="#4dd0e1", row=1, col=1,
        )
        fig.add_hline(
            y=trade_levels["tp2"], line_dash="dot", line_color="#66bb6a", line_width=1.2,
            annotation_text=f"TP2 {fmt_price(trade_levels['tp2'])}", annotation_position="top right",
            annotation_font_color="#66bb6a", row=1, col=1,
        )

    vol_colors = [TV_GREEN if c >= o else TV_RED for c, o in zip(df["close"], df["open"])]
    fig.add_trace(
        go.Bar(x=df["timestamp"], y=df["volume"], name="Volume", marker_color=vol_colors, opacity=0.75),
        row=2, col=1,
    )

    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=df["rsi14"], mode="lines", name="RSI 14", line=dict(color="#b388ff", width=1.4)),
        row=3, col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color=TV_RED, line_width=0.9, row=3, col=1)
    fig.add_hline(y=max_rsi, line_dash="dot", line_color=TV_YELLOW, line_width=0.9, row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color=TV_GREEN, line_width=0.9, row=3, col=1)

    fig.update_layout(
        height=690,
        margin=dict(l=12, r=12, t=28, b=12),
        paper_bgcolor=TV_BG,
        plot_bgcolor=TV_BG,
        font=dict(color=TV_TEXT, size=11),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        hovermode="x unified",
    )

    for r in [1, 2, 3]:
        fig.update_xaxes(
            gridcolor=TV_BORDER, showgrid=True, zeroline=False,
            showspikes=True, spikemode="across", spikethickness=1, spikecolor=TV_MUTED,
            row=r, col=1,
        )
        fig.update_yaxes(
            gridcolor=TV_BORDER, showgrid=True, zeroline=False, side="right",
            showspikes=True, spikemode="across", spikethickness=1, spikecolor=TV_MUTED,
            row=r, col=1,
        )

    fig.update_yaxes(title_text="Harga", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    return fig


# ---------------------------------------------------------------------------
# SIDEBAR & KONTROL UTAMA
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Kontrol Scanner")
    watchlist_raw = st.text_area(
        "Watchlist (pisahkan koma)",
        value=", ".join(DEFAULT_WATCHLIST),
        height=110,
        help="Contoh: XAUUSDT, BTCUSDT, ETHUSDT, SOLUSDT",
    )
    watchlist = [s.strip().upper() for s in watchlist_raw.split(",") if s.strip()]

    timeframe = st.selectbox("Timeframe", ["15m", "1h", "4h", "1d", "1w"], index=2)
    candle_limit = st.slider("Jumlah Candle", min_value=80, max_value=300, value=160, step=20)

    st.divider()
    st.subheader("Filter Anti-FOMO")
    max_atr_dist = st.slider("Maks. Jarak EMA20 (x ATR)", 1.0, 4.0, 2.0, 0.1)
    max_rsi = st.slider("Batas RSI Anti-Pucuk", 60, 80, 68, 1)
    only_valid = st.checkbox("Tampilkan hanya sinyal valid", value=False)
    hide_fomo = st.checkbox("Sembunyikan EXTENDED / PUCUK", value=False)

    st.divider()
    st.subheader("Overlay Chart")
    show_ema = st.checkbox("EMA 10 / 20 / 50", value=True)
    show_sr = st.checkbox("Support & Resistance (20)", value=True)
    show_trade_lines = st.checkbox("Garis SL / TP1 / TP2", value=True)

    if st.button("🔄 Refresh Data Sekarang", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# HEADER & BTC 4H REGIME GUARD
# ---------------------------------------------------------------------------
st.markdown("## 📊 Crypto & XAUUSDT TradingView-Style Scanner")
regime_text, is_risk_on, regime_err = get_btc_regime()
regime_cls = "regime-on" if is_risk_on else "regime-off"
st.markdown(f'<div class="regime-banner {regime_cls}">{regime_text}</div>', unsafe_allow_html=True)

results: List[Dict] = []
failed_details: List[Tuple[str, str]] = []

with st.spinner(f"Memindai {len(watchlist)} pair di timeframe {timeframe}..."):
    for sym in watchlist:
        res, err = analyze_symbol(sym, timeframe, candle_limit, max_atr_dist, max_rsi)
        if res:
            results.append(res)
        else:
            failed_details.append((sym, err or "Tidak diketahui"))

if not results:
    st.error("Belum ada data pair yang berhasil dimuat dari semua sumber API.")
    with st.expander("Lihat Detail Error Koneksi API"):
        if regime_err:
            st.write(f"**BTCUSDT (4H):** {regime_err}")
        for sym, err in failed_details[:5]:
            st.write(f"**{sym}:** {err}")
    st.stop()

if failed_details:
    st.caption(f"Pair belum tersedia: {', '.join(s for s, _ in failed_details)}")

filtered_results = results
if only_valid:
    filtered_results = [r for r in filtered_results if r["has_valid_signal"]]
if hide_fomo:
    filtered_results = [r for r in filtered_results if r["fomo_status"] == "AMAN"]

# ---------------------------------------------------------------------------
# PILIH PAIR & TAMPILKAN METRIK + CHART
# ---------------------------------------------------------------------------
available_symbols = [r["symbol"] for r in results]
col_sel, col_info = st.columns([1.2, 3.8])
with col_sel:
    selected_symbol = st.selectbox("Pilih Pair untuk Chart", available_symbols, index=0)

selected = next(r for r in results if r["symbol"] == selected_symbol)
with col_info:
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Harga", fmt_price(selected["price"]), f"{selected['candle_chg']:+.2f}%")
    m2.metric("RSI (14)", f"{selected['rsi']:.1f}", selected["fomo_status"])
    m3.metric("Jarak EMA20", f"{selected['dist_ema20_atr']:+.2f}x ATR", selected["trend"])
    m4.metric("Room ke Res.", f"{selected['room_to_res_pct']:.2f}%", f"ATR {selected['atr_pct']:.2f}%")
    m5.metric("Sumber", selected["source"], selected["signal"])

# ---------------------------------------------------------------------------
# KALKULATOR TRADE PLAN (RISK/REWARD)
# ---------------------------------------------------------------------------
with st.expander("🧮 Kalkulator Trade Plan & Risk/Reward (Otomatis)", expanded=True):
    tc1, tc2, tc3, tc4, tc5 = st.columns(5)
    equity_usdt = tc1.number_input("Modal Akun (USDT)", min_value=10.0, value=1000.0, step=100.0)
    risk_pct = tc2.number_input("Risiko / Trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    sl_atr_mult = tc3.number_input("SL (x ATR)", min_value=0.5, max_value=5.0, value=1.5, step=0.1)
    tp1_atr_mult = tc4.number_input("TP1 (x ATR)", min_value=0.5, max_value=6.0, value=1.5, step=0.1)
    tp2_atr_mult = tc5.number_input("TP2 (x ATR)", min_value=1.0, max_value=10.0, value=3.0, step=0.2)

    entry = selected["price"]
    atr = selected["atr"]
    sl_price = max(entry - sl_atr_mult * atr, 0.0)
    tp1_price = entry + tp1_atr_mult * atr
    tp2_price = entry + tp2_atr_mult * atr

    risk_usdt = equity_usdt * (risk_pct / 100.0)
    sl_dist = max(entry - sl_price, 1e-12)
    qty = risk_usdt / sl_dist
    pos_usdt = qty * entry
    rr_tp2 = (tp2_price - entry) / sl_dist

    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Ukuran Posisi", f"${pos_usdt:,.2f}", f"Risk ${risk_usdt:,.2f}")
    rc2.metric("Stop Loss (SL)", fmt_price(sl_price), f"{((sl_price - entry) / entry) * 100:.2f}%")
    rc3.metric("Take Profit 1", fmt_price(tp1_price), f"+{((tp1_price - entry) / entry) * 100:.2f}%")
    rc4.metric("Take Profit 2", fmt_price(tp2_price), f"+{((tp2_price - entry) / entry) * 100:.2f}% (R:R 1:{rr_tp2:.1f})")

trade_levels = {"sl": sl_price, "tp1": tp1_price, "tp2": tp2_price} if show_trade_lines else None
fig = build_tv_chart(selected, show_ema=show_ema, show_sr=show_sr, trade_levels=trade_levels, max_rsi=float(max_rsi))
st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------------------------
# TABEL RADAR / SCREENER MULTI-PAIR
# ---------------------------------------------------------------------------
st.markdown(f"### 📡 Radar Watchlist ({len(filtered_results)}/{len(results)} pair)")
table_rows = [
    {
        "Pair": r["symbol"],
        "Harga": fmt_price(r["price"]),
        "Candle %": round(r["candle_chg"], 2),
        "Trend": r["trend"],
        "RSI (14)": round(r["rsi"], 1),
        "Dist EMA20 (ATR)": round(r["dist_ema20_atr"], 2),
        "ATR %": round(r["atr_pct"], 2),
        "Room Res %": round(r["room_to_res_pct"], 2),
        "Sinyal": r["signal"],
        "Anti-FOMO": r["fomo_status"],
        "Sumber": r["source"],
    }
    for r in filtered_results
]

if table_rows:
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
else:
    st.info("Tidak ada pair yang lolos filter saat ini. Coba nonaktifkan filter di sidebar.")

st.caption(
    "Catatan: Data bersifat read-only dari API publik (ramah Streamlit Cloud & lokal). "
    "Gunakan selalu konfirmasi candle close dan disiplin risiko."
)
