import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time
from datetime import datetime

st.set_page_config(
    page_title="ETH vs SOL Live Premium Gauge",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------- Live Data Functions --------------------
def get_live_prices():
    """Always fetch fresh current prices."""
    url = "https://api.coingecko.com/api/v3/simple/price"
    params = {
        "ids": "ethereum,solana",
        "vs_currencies": "usd",
        "include_market_cap": "true",
        "include_24hr_change": "true",
        "include_24hr_vol": "true"
    }
    r = requests.get(url, params=params, timeout=8)
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=120)
def get_historical(days=90):
    eth = requests.get(
        "https://api.coingecko.com/api/v3/coins/ethereum/market_chart",
        params={"vs_currency": "usd", "days": days},
        timeout=12
    )
    eth.raise_for_status()
    sol = requests.get(
        "https://api.coingecko.com/api/v3/coins/solana/market_chart",
        params={"vs_currency": "usd", "days": days},
        timeout=12
    )
    sol.raise_for_status()

    eth_json = eth.json()
    sol_json = sol.json()

    eth_df = pd.DataFrame(eth_json["prices"], columns=["ts", "eth_price"])
    eth_mc = pd.DataFrame(eth_json["market_caps"], columns=["ts", "eth_mc"])
    sol_df = pd.DataFrame(sol_json["prices"], columns=["ts", "sol_price"])
    sol_mc = pd.DataFrame(sol_json["market_caps"], columns=["ts", "sol_mc"])

    df = eth_df.merge(eth_mc, on="ts").merge(sol_df, on="ts").merge(sol_mc, on="ts")
    df["date"] = pd.to_datetime(df["ts"], unit="ms")
    df["eth_sol_ratio"] = df["eth_price"] / df["sol_price"]
    df["sol_eth_mcap_ratio"] = df["sol_mc"] / df["eth_mc"]
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=300)
def get_tvl_and_fees():
    """Fetch DefiLlama chain TVLs and 24h chain fees (free endpoints, no key)."""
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
    """Fetch latest Binance USD-M perp funding rates for ETH and SOL."""
    out = {}
    for sym, key in [("ETHUSDT", "eth"), ("SOLUSDT", "sol")]:
        r = requests.get(
            "https://fapi.binance.com/fapi/v1/premiumIndex",
            params={"symbol": sym},
            timeout=8,
        )
        r.raise_for_status()
        payload = r.json()
        out[key] = float(payload["lastFundingRate"]) * 100.0  # % per 8h interval
    out["spread_bps"] = (out["eth"] - out["sol"]) * 100.0
    return out


def calc_zscore(series, window=30):
    mean = series.rolling(window=window, min_periods=10).mean()
    std = series.rolling(window=window, min_periods=10).std()
    return (series - mean) / std


# -------------------- Sidebar --------------------
st.sidebar.header("Live Controls")
days = st.sidebar.selectbox("Historical lookback", [30, 90, 180, 365], index=1)
z_window = st.sidebar.slider("Z-score window (days)", 14, 60, 30)

auto_refresh = st.sidebar.checkbox("🔥 Auto-refresh every 30 seconds", value=True)
refresh_interval = 30

if st.sidebar.button("⚡ FORCE LIVE REFRESH NOW", use_container_width=True):
    st.cache_data.clear()
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.caption(f"Last updated: {datetime.now().strftime('%H:%M:%S')}")

# -------------------- Main --------------------
st.title("🔥 ETH vs SOL — Live Premium Gauge")
st.markdown("**Real-time relative valuation.** Who is the market currently treating like the main character?")

# Live prices
try:
    data = get_live_prices()
    eth_price = data["ethereum"]["usd"]
    sol_price = data["solana"]["usd"]
    eth_mc = data["ethereum"]["usd_market_cap"]
    sol_mc = data["solana"]["usd_market_cap"]
    eth_chg = data["ethereum"].get("usd_24h_change", 0)
    sol_chg = data["solana"].get("usd_24h_change", 0)

    ratio = eth_price / sol_price
    mcap_ratio = sol_mc / eth_mc
except Exception as e:
    st.error(f"Live data failed: {e}")
    st.stop()

# Core price metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("ETH", f"${eth_price:,.2f}", f"{eth_chg:+.2f}%")
c2.metric("SOL", f"${sol_price:,.2f}", f"{sol_chg:+.2f}%")
c3.metric("ETH / SOL Ratio", f"{ratio:.2f}", help="Higher = ETH premium")
c4.metric("SOL / ETH MCap", f"{mcap_ratio:.3f}", help="SOL size relative to ETH")

# Fundamentals & Derivatives: TVL Ratio, Fees Multiple (P/F), Funding Rates
try:
    llama = get_tvl_and_fees()
    tvl_ratio = llama["tvl_ratio"]
    eth_pf = (eth_mc / (llama["eth_fees_24h"] * 365)) if llama["eth_fees_24h"] else None
    sol_pf = (sol_mc / (llama["sol_fees_24h"] * 365)) if llama["sol_fees_24h"] else None
    pf_ratio = (eth_pf / sol_pf) if (eth_pf and sol_pf) else None
except Exception as e:
    st.warning(f"TVL / Fees unavailable: {e}")
    llama = None
    tvl_ratio = eth_pf = sol_pf = pf_ratio = None

try:
    funding = get_funding_rates()
except Exception as e:
    st.warning(f"Funding rates unavailable: {e}")
    funding = None

f1, f2, f3, f4 = st.columns(4)
f1.metric(
    "SOL / ETH TVL",
    f"{tvl_ratio:.3f}" if tvl_ratio is not None else "N/A",
    help="SOL TVL relative to ETH TVL (DefiLlama)"
)
f2.metric(
    "ETH P/F (Ann.)",
    f"{eth_pf:.1f}x" if eth_pf is not None else "N/A",
    help="ETH Market Cap / Annualized 24h Fees"
)
f3.metric(
    "SOL P/F (Ann.)",
    f"{sol_pf:.1f}x" if sol_pf is not None else "N/A",
    help="SOL Market Cap / Annualized 24h Fees"
)
f4.metric(
    "Funding Spread (ETH-SOL)",
    f"{funding['spread_bps']:+.1f} bps" if funding is not None else "N/A",
    help="ETH vs SOL Binance USD-M 8h funding rate spread. Positive = ETH longs paying more."
)

# Extra detail strip for funding & fee levels
if funding or (llama and (llama["eth_tvl"] or llama["eth_fees_24h"])):
    with st.expander("Underlying TVL, Fees & Funding Details"):
        d1, d2, d3 = st.columns(3)
        if llama:
            eth_tvl_b = (llama["eth_tvl"] or 0) / 1e9
            sol_tvl_b = (llama["sol_tvl"] or 0) / 1e9
            d1.write(f"**ETH TVL:** ${eth_tvl_b:,.2f}B\n\n**SOL TVL:** ${sol_tvl_b:,.2f}B")
            eth_f = llama["eth_fees_24h"]
            sol_f = llama["sol_fees_24h"]
            d2.write(
                f"**ETH 24h Fees:** {f'${eth_f:,.0f}' if eth_f else 'N/A'}\n\n"
                f"**SOL 24h Fees:** {f'${sol_f:,.0f}' if sol_f else 'N/A'}\n\n"
                f"**P/F Relative (ETH/SOL):** {f'{pf_ratio:.2f}x' if pf_ratio else 'N/A'}"
            )
        if funding:
            d3.write(
                f"**ETH 8h Funding:** {funding['eth']:+.4f}%\n\n"
                f"**SOL 8h Funding:** {funding['sol']:+.4f}%"
            )

# Live verdict
if ratio > 27.5:
    st.success("🟢 **ETH is the premium right now.** Market is paying up for the 'quality' chain.")
elif ratio < 23:
    st.error("🔴 **SOL is getting the premium treatment.** Risk-on capital is chasing speed & narrative.")
else:
    st.warning("🟡 Neutral zone — neither side is stretched hard.")

st.markdown("---")

# Historical + Z-score
with st.spinner("Loading ratio history..."):
    hist = get_historical(days=days)

hist["zscore"] = calc_zscore(hist["eth_sol_ratio"], window=z_window)
latest_z = hist["zscore"].iloc[-1] if not hist["zscore"].isna().all() else 0

z1, z2 = st.columns([1, 3])
with z1:
    st.metric("Live Z-Score", f"{latest_z:.2f}")
    if latest_z > 1.5:
        st.success("ETH looking stretched expensive")
    elif latest_z < -1.5:
        st.error("SOL looking stretched expensive")
    else:
        st.info("Inside normal range")

with z2:
    st.caption(f"Z-score of ETH/SOL ratio over a {z_window}-day window. Extreme readings often precede rotations.")

# Charts
fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    subplot_titles=("ETH/SOL Price Ratio (Live)", "SOL/ETH Market Cap Ratio", "Z-Score"),
    row_heights=[0.42, 0.29, 0.29]
)

fig.add_trace(go.Scatter(
    x=hist["date"], y=hist["eth_sol_ratio"],
    name="ETH/SOL", line=dict(color="#627EEA", width=2.2)
), row=1, col=1)

fig.add_trace(go.Scatter(
    x=hist["date"], y=hist["sol_eth_mcap_ratio"],
    name="MCap Ratio", line=dict(color="#14F195", width=2.2)
), row=2, col=1)

fig.add_trace(go.Scatter(
    x=hist["date"], y=hist["zscore"],
    name="Z-Score", line=dict(color="#FF6B6B", width=2)
), row=3, col=1)

fig.add_hline(y=1.5, line_dash="dash", line_color="#00ff88", row=3, col=1)
fig.add_hline(y=-1.5, line_dash="dash", line_color="#ff4444", row=3, col=1)
fig.add_hline(y=0, line_dash="dot", line_color="gray", row=3, col=1)

fig.update_layout(
    height=880,
    template="plotly_dark",
    showlegend=False,
    margin=dict(t=50, b=30)
)
st.plotly_chart(fig, use_container_width=True)

# Relative performance
st.subheader("Relative Performance")
perf = []
for w in [7, 30, 90]:
    if len(hist) > w + 5:
        eth_ret = (hist["eth_price"].iloc[-1] / hist["eth_price"].iloc[-w] - 1) * 100
        sol_ret = (hist["sol_price"].iloc[-1] / hist["sol_price"].iloc[-w] - 1) * 100
        perf.append({
            "Window": f"{w}d",
            "ETH %": round(eth_ret, 2),
            "SOL %": round(sol_ret, 2),
            "ETH vs SOL (pp)": round(eth_ret - sol_ret, 2)
        })
st.dataframe(pd.DataFrame(perf), use_container_width=True, hide_index=True)

st.caption("Data: CoinGecko • DefiLlama • Binance USD-M Futures • Auto-refresh keeps it live • Not financial advice")

# Auto-refresh logic
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()
