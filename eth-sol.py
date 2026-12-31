import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st

# --- INITIAL SETTINGS ---
warnings.filterwarnings("ignore")
st.set_page_config(layout="wide", page_title="Revelation Engine Professional — ETH vs SOL")

TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d", "1mo"]
LOOKBACKS = ["1d", "3d", "7d", "1mo", "3mo", "1y", "30y"]
FREQ_MAP = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
    "1mo": 43800,
}

# --- SIDEBAR & REFRESH ---
if "refresh_count" not in st.session_state:
    st.session_state.refresh_count = 0

with st.sidebar:
    st.header("⚙️ Engine Configuration")
    primary_ticker = st.text_input("Primary Ticker", value="BTC-USD").strip().upper()

    timeframe = st.selectbox("Primary Interval", TIMEFRAMES, index=1)
    lookback = st.selectbox("Data Lookback", LOOKBACKS, index=2)

    st.divider()
    st.subheader("Multi-TF ETH / SOL Matrix")
    multi_tfs = st.multiselect(
        "ETH & SOL Timeframes",
        options=TIMEFRAMES,
        default=["15m", "1h", "4h", "1d"],
    )
    multi_lookback = st.selectbox("Multi-TF Lookback", ["3d", "7d", "1mo", "3mo", "1y"], index=2)

    st.divider()
    st.subheader("EMA & Stats Settings")
    ema_fast = st.number_input("Fast EMA", min_value=2, value=30)
    ema_slow = st.number_input("Slow EMA", min_value=3, value=72)
    z_win = st.number_input("Z-Score Window", min_value=5, value=20)

    st.divider()
    st.subheader("🎚️ Smoothing Controls")
    smooth_period = st.number_input("Global Z-Smoothing", min_value=1, value=3)
    usdt_smooth_period = st.number_input("USDT/BTC Smoothing", min_value=1, value=3)

    st.divider()
    st.subheader("⏱️ Auto-Refresh")
    auto_refresh = st.checkbox("Auto-refresh (non-blocking)", value=False)
    refresh_sec = st.slider("Interval (seconds)", min_value=15, max_value=300, value=30, step=15)

    if st.button("🔄 REFRESH & SYNC DATA", use_container_width=True):
        st.cache_data.clear()
        st.session_state.refresh_count += 1
        st.rerun()


# --- YAHOO FINANCE DATA ENGINE ---
def fetch_yahoo_direct(ticker: str, interval: str, range_str: str) -> pd.DataFrame:
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
        params = {"interval": interval, "range": range_str}
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        payload = response.json()
        result = payload["chart"]["result"][0]
        quote = result["indicators"]["quote"][0]
        df = pd.DataFrame(
            {
                "Open": quote["open"],
                "High": quote["high"],
                "Low": quote["low"],
                "Close": quote["close"],
            },
            index=pd.to_datetime(result["timestamp"], unit="s"),
        )
        return df.ffill().dropna()
    except Exception:
        return pd.DataFrame()


def filter_confirmed_bars(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    if df.empty:
        return df
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    mins = FREQ_MAP.get(tf, 1)
    return df[df.index + pd.Timedelta(minutes=mins) <= now_utc]


@st.cache_data(ttl=15)
def get_iron_data(main_t: str, tf: str, lb: str, refresh_id: int) -> dict:
    tickers = list(dict.fromkeys([main_t, "BTC-USD", "ETH-USD", "SOL-USD", "PAXG-USD", "USDT-USD", "^VIX"]))
    results = {}
    with ThreadPoolExecutor(max_workers=7) as executor:
        futures = {executor.submit(fetch_yahoo_direct, s, tf, lb): s for s in tickers}
        for fut in futures:
            results[futures[fut]] = fut.result()
    return results


@st.cache_data(ttl=60)
def get_multi_tf_eth_sol(tfs: tuple, lb: str, refresh_id: int) -> dict:
    """Fetch ETH-USD and SOL-USD across multiple Yahoo Finance timeframes."""
    jobs = [(tf, sym) for tf in tfs for sym in ("ETH-USD", "SOL-USD")]
    raw = {}
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = {executor.submit(fetch_yahoo_direct, sym, tf, lb): (tf, sym) for tf, sym in jobs}
        for fut in futures:
            raw[futures[fut]] = fut.result()

    out = {}
    for tf in tfs:
        eth_df = filter_confirmed_bars(raw.get((tf, "ETH-USD"), pd.DataFrame()), tf)
        sol_df = filter_confirmed_bars(raw.get((tf, "SOL-USD"), pd.DataFrame()), tf)
        if eth_df.empty or sol_df.empty:
            continue
        aligned = pd.DataFrame(index=eth_df.index.union(sol_df.index).sort_values())
        aligned["eth_close"] = eth_df["Close"].reindex(aligned.index).ffill().bfill()
        aligned["sol_close"] = sol_df["Close"].reindex(aligned.index).ffill().bfill()
        aligned["sol_eth_ratio"] = aligned["sol_close"] / (aligned["eth_close"] + 1e-9)
        aligned["eth_sol_ratio"] = aligned["eth_close"] / (aligned["sol_close"] + 1e-9)
        win = max(5, min(int(z_win), max(5, len(aligned) // 3)))
        mean = aligned["sol_eth_ratio"].rolling(win, min_periods=max(3, win // 2)).mean()
        std = aligned["sol_eth_ratio"].rolling(win, min_periods=max(3, win // 2)).std() + 1e-9
        aligned["z_sol_eth"] = ((aligned["sol_eth_ratio"] - mean) / std).ewm(span=int(smooth_period), adjust=False).mean()
        out[tf] = aligned
    return out


@st.cache_data(ttl=300)
def get_tvl_and_fees():
    chains_resp = requests.get("https://api.llama.fi/v2/chains", timeout=10)
    chains_resp.raise_for_status()
    chains = {c.get("name", "").lower(): c for c in chains_resp.json()}

    eth_tvl = chains.get("ethereum", {}).get("tvl")
    sol_tvl = chains.get("solana", {}).get("tvl")

    fees_resp = requests.get(
        "https://api.llama.fi/overview/fees",
        params={"excludeTotalDataChart": "true", "excludeTotalDataChartBreakdown": "true"},
        timeout=12,
    )
    fees_resp.raise_for_status()
    protocols = fees_resp.json().get("protocols", [])

    def chain_fees_24h(chain_name: str):
        total = 0.0
        found = False
        target = chain_name.lower()
        for p in protocols:
            p_chains = [c.lower() for c in (p.get("chains") or [])]
            if target in p_chains and p.get("total24h") is not None:
                if p.get("category") == "Chain" or p.get("name", "").lower() == target:
                    total += float(p["total24h"])
                    found = True
        return total if found else None

    return {
        "eth_tvl": eth_tvl,
        "sol_tvl": sol_tvl,
        "tvl_ratio": (sol_tvl / eth_tvl) if (eth_tvl and sol_tvl) else None,
        "eth_fees_24h": chain_fees_24h("ethereum"),
        "sol_fees_24h": chain_fees_24h("solana"),
    }


@st.cache_data(ttl=60)
def get_funding_rates():
    out = {}
    for sym, key in [("ETHUSDT", "eth"), ("SOLUSDT", "sol")]:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/premiumIndex",
            params={"symbol": sym},
            timeout=8,
        )
        r.raise_for_status()
        payload = r.json()
        out[key] = float(payload["lastFundingRate"]) * 100.0
    out["spread_bps"] = (out["eth"] - out["sol"]) * 100.0
    return out


def get_z_smoothed(series: pd.Series, win: int, smooth: int) -> pd.Series:
    raw_z = (series - series.rolling(win, min_periods=max(3, win // 2)).mean()) / (
        series.rolling(win, min_periods=max(3, win // 2)).std() + 1e-9
    )
    return raw_z.ewm(span=smooth, adjust=False).mean()


# --- MAIN HEADER ---
st.title("⚖️ Revelation Engine Professional — Yahoo Finance + ETH/SOL Multi-TF")
now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

data_map = get_iron_data(primary_ticker, timeframe, lookback, st.session_state.refresh_count)
main_df = filter_confirmed_bars(data_map.get(primary_ticker, pd.DataFrame()), timeframe)
btc_df = filter_confirmed_bars(data_map.get("BTC-USD", pd.DataFrame()), timeframe)

if main_df.empty:
    st.error("❌ Data Sync Failed or no confirmed bars in window. Please refresh.")
    st.stop()

# --- ALIGNMENT ---
idx = main_df.index

def sync(sym: str) -> pd.Series:
    d = filter_confirmed_bars(data_map.get(sym, pd.DataFrame()), timeframe)
    return d["Close"].reindex(idx).ffill().bfill() if not d.empty else pd.Series(0.0, index=idx)

p_c = sync("PAXG-USD")
b_c = sync("BTC-USD")
e_c = sync("ETH-USD")
s_c = sync("SOL-USD")
u_c = sync("USDT-USD")
v_c = sync("^VIX")

pb_ratio = p_c / (b_c + 1e-9)
be_ratio = b_c / (e_c + 1e-9)
ub_ratio = u_c / (b_c + 1e-9)
sol_eth_ratio = s_c / (e_c + 1e-9)
eth_sol_ratio = e_c / (s_c + 1e-9)

# --- CALCULATIONS ---
main_df["EMA_30"] = main_df["Close"].ewm(span=int(ema_fast), adjust=False).mean()
main_df["EMA_72"] = main_df["Close"].ewm(span=int(ema_slow), adjust=False).mean()
main_df["Spread"] = main_df["EMA_30"] - main_df["EMA_72"]

main_df["Z_EMA"] = get_z_smoothed(main_df["Spread"], int(z_win), int(smooth_period))
main_df["Z_GOLD_BTC"] = get_z_smoothed(pb_ratio, int(z_win), int(smooth_period))
main_df["Z_BTC_ETH"] = get_z_smoothed(be_ratio, int(z_win), int(smooth_period))
main_df["Z_USDT"] = get_z_smoothed(ub_ratio, int(z_win), int(usdt_smooth_period))
main_df["Z_VIX"] = get_z_smoothed(v_c, int(z_win), 3)
main_df["SOL_ETH_RATIO"] = sol_eth_ratio
main_df["ETH_SOL_RATIO"] = eth_sol_ratio
main_df["Z_SOL_ETH"] = get_z_smoothed(sol_eth_ratio, int(z_win), int(smooth_period))

main_df["EXP_USDT_GOLD"] = np.exp(main_df["Z_USDT"] - main_df["Z_GOLD_BTC"])
main_df["EXP_GOLD_ALTS"] = np.exp(main_df["Z_GOLD_BTC"] - main_df["Z_BTC_ETH"])

# Revelation P/D logic
rng = (main_df["High"] - main_df["Low"]) + 1e-9
pd_v = 1.0 - ((2 * main_df["Close"] - (main_df["High"] + main_df["Low"])) / rng)
up_move = main_df["High"] - main_df["High"].shift(1)
dw_move = main_df["Low"].shift(1) - main_df["Low"]
h_vals, phases = [], []
for up, dw, val in zip(up_move, dw_move, pd_v):
    if up > dw and up > 0:
        phases.append("Dp" if val > 1.0 else "rP")
        h_vals.append(val)
    elif dw > up and dw > 0:
        phases.append("rD" if val > 1.0 else "Ad")
        h_vals.append(-val)
    else:
        phases.append("Neutral")
        h_vals.append(0.0)
main_df["H_Val"] = h_vals
main_df["Phase"] = phases

# --- TOP METRICS ---
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("UTC Time", now_utc.strftime("%H:%M:%S"))
m2.metric("Last Confirmed Bar", main_df.index[-1].strftime("%Y-%m-%d %H:%M"), delta="LOCKED")
m3.metric("BTC-USD (Yahoo)", f"${b_c.iloc[-1]:,.2f}")
m4.metric("SOL / ETH Ratio", f"{sol_eth_ratio.iloc[-1]:.5f}")
m5.metric("Z(SOL/ETH)", f"{main_df['Z_SOL_ETH'].iloc[-1]:+.2f}")

# --- FUNDAMENTALS & FUNDING (OPTIONAL ENRICHMENT) ---
try:
    llama = get_tvl_and_fees()
    tvl_ratio = llama["tvl_ratio"]
    eth_pf = (llama["eth_tvl"] / (llama["eth_fees_24h"] * 365)) if (llama["eth_tvl"] and llama["eth_fees_24h"]) else None
    sol_pf = (llama["sol_tvl"] / (llama["sol_fees_24h"] * 365)) if (llama["sol_tvl"] and llama["sol_fees_24h"]) else None
except Exception:
    tvl_ratio = eth_pf = sol_pf = None

try:
    funding = get_funding_rates()
except Exception:
    funding = None

f1, f2, f3, f4 = st.columns(4)
f1.metric("SOL / ETH TVL", f"{tvl_ratio:.3f}" if tvl_ratio else "N/A")
f2.metric("ETH TVL/Fees (Ann.)", f"{eth_pf:.1f}x" if eth_pf else "N/A")
f3.metric("SOL TVL/Fees (Ann.)", f"{sol_pf:.1f}x" if sol_pf else "N/A")
f4.metric(
    "Funding Spread (ETH-SOL)",
    f"{funding['spread_bps']:+.1f} bps" if funding else "N/A",
)

# --- 1. BTC-USD PRICE CHART ---
st.subheader("🟠 BTC-USD Price Chart (Yahoo Finance)")
if not btc_df.empty:
    btc_ema_fast = btc_df["Close"].ewm(span=int(ema_fast), adjust=False).mean()
    btc_ema_slow = btc_df["Close"].ewm(span=int(ema_slow), adjust=False).mean()
    fig_btc = go.Figure()
    fig_btc.add_trace(
        go.Candlestick(
            x=btc_df.index,
            open=btc_df["Open"],
            high=btc_df["High"],
            low=btc_df["Low"],
            close=btc_df["Close"],
            name="BTC-USD",
        )
    )
    fig_btc.add_trace(go.Scatter(x=btc_df.index, y=btc_ema_fast, name=f"EMA {ema_fast}", line=dict(color="#FF8C00", width=2)))
    fig_btc.add_trace(go.Scatter(x=btc_df.index, y=btc_ema_slow, name=f"EMA {ema_slow}", line=dict(color="#0000FF", width=2)))
    fig_btc.update_layout(height=420, template="plotly_white", xaxis_rangeslider_visible=False, margin=dict(t=30, b=20))
    st.plotly_chart(fig_btc, use_container_width=True)

# --- 2. MULTI-TIMEFRAME SOL vs ETH Z-RATIO TIME SERIES ---
st.subheader("📐 Multi-Timeframe SOL vs ETH Time Series (Z-Ratio Focus)")
mtf_data = get_multi_tf_eth_sol(tuple(multi_tfs), multi_lookback, st.session_state.refresh_count)

if mtf_data:
    fig_mtf = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.11,
        subplot_titles=(
            "Z-Score of SOL/ETH Ratio Across Timeframes (Primary Focus)",
            "SOL/ETH Ratio Time Series Across Timeframes",
        ),
    )
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
    for i, (tf, df_tf) in enumerate(mtf_data.items()):
        color = palette[i % len(palette)]
        fig_mtf.add_trace(
            go.Scatter(x=df_tf.index, y=df_tf["z_sol_eth"], mode="lines", name=f"Z(SOL/ETH) {tf}", line=dict(color=color, width=2)),
            row=1,
            col=1,
        )
        fig_mtf.add_trace(
            go.Scatter(x=df_tf.index, y=df_tf["sol_eth_ratio"], mode="lines", name=f"SOL/ETH {tf}", line=dict(color=color, width=1.8, dash="dot")),
            row=2,
            col=1,
        )

    fig_mtf.add_hline(y=2.0, line_dash="dash", line_color="green", row=1, col=1)
    fig_mtf.add_hline(y=-2.0, line_dash="dash", line_color="red", row=1, col=1)
    fig_mtf.add_hline(y=0.0, line_dash="dot", line_color="gray", row=1, col=1)
    fig_mtf.update_layout(height=720, template="plotly_white", margin=dict(t=50, b=30))
    st.plotly_chart(fig_mtf, use_container_width=True)

    snapshot_rows = []
    for tf, df_tf in mtf_data.items():
        snapshot_rows.append(
            {
                "TF": tf,
                "ETH Close": round(df_tf["eth_close"].iloc[-1], 2),
                "SOL Close": round(df_tf["sol_close"].iloc[-1], 2),
                "SOL/ETH": round(df_tf["sol_eth_ratio"].iloc[-1], 5),
                "Z(SOL/ETH)": round(df_tf["z_sol_eth"].iloc[-1], 3),
            }
        )
    st.dataframe(pd.DataFrame(snapshot_rows), use_container_width=True, hide_index=True)
else:
    st.info("No multi-timeframe ETH/SOL data returned for the selected lookback.")

# --- 3. 10-LAYER REVELATION ENGINE PLOT ---
st.subheader("⚖️ Revelation Engine Stack (Including SOL/ETH Z-Ratio)")
fig = make_subplots(
    rows=10,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.012,
    row_heights=[0.18, 0.07, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.12],
    subplot_titles=(
        f"1. {primary_ticker} Price & EMAs",
        "2. Revelation P/D Intensity",
        "3. EMA Spread Z-Score",
        "4. Gold / BTC Z-Score",
        "5. BTC / ETH Z-Score",
        "6. USDT / BTC Dominance Z-Score",
        "7. VIX Volatility Z-Score",
        "8. Z(SOL / ETH) Ratio",
        "9. EXP(Z_USDT − Z_GOLD_BTC)",
        "10. EXP(Z_GOLD_BTC − Z_BTC_ETH)",
    ),
)

fig.add_trace(
    go.Candlestick(
        x=main_df.index,
        open=main_df["Open"],
        high=main_df["High"],
        low=main_df["Low"],
        close=main_df["Close"],
        name="Price",
        increasing_line_color="#26a69a",
        decreasing_line_color="#ef5350",
    ),
    row=1,
    col=1,
)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["EMA_30"], line=dict(color="#FF8C00", width=2), name="EMA 30"), row=1, col=1)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["EMA_72"], line=dict(color="#0000FF", width=2), name="EMA 72"), row=1, col=1)

fig.add_trace(
    go.Bar(
        x=main_df.index,
        y=main_df["H_Val"],
        marker_color=[{"rD": "#FF0000", "Ad": "#FFA500", "rP": "#00FF00", "Dp": "#006400"}.get(p, "#D3D3D3") for p in main_df["Phase"]],
        name="P/D",
    ),
    row=2,
    col=1,
)

fig.add_trace(go.Scatter(x=main_df.index, y=main_df["Z_EMA"], line=dict(color="#D35400", width=2), name="Z-EMA"), row=3, col=1)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["Z_GOLD_BTC"], line=dict(color="#C0392B", width=2), name="Z-Gold"), row=4, col=1)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["Z_BTC_ETH"], line=dict(color="#2980B9", width=2), name="Z-Alts"), row=5, col=1)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["Z_USDT"], line=dict(color="#000000", width=2.5), name="Z-USDT"), row=6, col=1)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["Z_VIX"], line=dict(color="#8E44AD", width=2), name="Z-VIX"), row=7, col=1)
fig.add_trace(go.Scatter(x=main_df.index, y=main_df["Z_SOL_ETH"], line=dict(color="#00A896", width=2.5), name="Z(SOL/ETH)"), row=8, col=1)

fig.add_trace(go.Scatter(x=main_df.index, y=main_df["EXP_USDT_GOLD"], line=dict(color="#E74C3C", width=2.5), name="EXP(Z_USDT−Z_GOLD)"), row=9, col=1)
fig.add_hline(y=1.0, line_dash="dash", line_color="black", row=9, col=1, opacity=0.4)

fig.add_trace(go.Scatter(x=main_df.index, y=main_df["EXP_GOLD_ALTS"], line=dict(color="#27AE60", width=2.5), name="EXP(Z_GOLD−Z_BTCETH)"), row=10, col=1)
fig.add_hline(y=1.0, line_dash="dash", line_color="black", row=10, col=1, opacity=0.4)

for r in [3, 4, 5, 6, 7, 8]:
    t = 1.8 if r == 5 else 2.0
    fig.add_hline(y=t, line_dash="dash", line_color="black", row=r, col=1, opacity=0.3)
    fig.add_hline(y=-t, line_dash="dash", line_color="black", row=r, col=1, opacity=0.3)
    fig.add_hline(y=0, line_width=1, line_color="black", row=r, col=1, opacity=0.1)

fig.update_layout(
    height=2250,
    template="plotly_white",
    xaxis_rangeslider_visible=False,
    showlegend=True,
    font=dict(color="black"),
    margin=dict(t=80, b=50, l=10, r=10),
)
st.plotly_chart(fig, use_container_width=True)

# --- DATA TABLE ---
st.subheader("📋 Output Data Stream (Confirmed Values Only)")
cols = [
    "Close",
    "EMA_30",
    "EMA_72",
    "SOL_ETH_RATIO",
    "Z_SOL_ETH",
    "H_Val",
    "Z_EMA",
    "Z_GOLD_BTC",
    "Z_BTC_ETH",
    "Z_USDT",
    "Z_VIX",
    "EXP_USDT_GOLD",
    "EXP_GOLD_ALTS",
    "Phase",
]
st.dataframe(main_df[cols].sort_index(ascending=False).head(1000).round(4), use_container_width=True)

# --- NON-BLOCKING AUTO-REFRESH ---
if auto_refresh:
    if hasattr(st, "fragment"):
        @st.fragment(run_every=refresh_sec)
        def _heartbeat():
            st.caption(f"Auto-refresh active ({refresh_sec}s) • Last sync: {datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC")
        _heartbeat()
    else:
        import time
        time.sleep(refresh_sec)
        st.rerun()
