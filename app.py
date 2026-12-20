"""Interactive version of the simulator. Run it with:
    streamlit run app.py
"""
from datetime import date

import streamlit as st

from montecarlo import analysis, charts
from montecarlo.data import demo_prices, load_prices

st.set_page_config(page_title="Monte Carlo Price Simulator", layout="wide")
st.title("Monte Carlo Price Simulator")
st.caption("A single price forecast is close to meaningless. This shows the whole range of outcomes instead.")

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", "AAPL").strip().upper()
    start = st.date_input("History starts (used to estimate drift and volatility)", date(2015, 1, 1))
    days = st.slider("Trading days to simulate", 21, 756, 252, 21)
    n_paths = st.select_slider("Number of paths", [1_000, 5_000, 10_000, 50_000, 100_000], value=10_000)
    seed = st.number_input("Random seed", value=42, step=1)
    demo = st.checkbox("Use simulated demo prices (offline)", value=False)

if not ticker:
    st.warning("Enter a ticker.")
    st.stop()


@st.cache_data(show_spinner="Downloading prices...")
def get_history(ticker, start, demo):
    if demo:
        return demo_prices([ticker], start=str(start))[ticker]
    return load_prices([ticker], start=str(start))[ticker]


try:
    history = get_history(ticker, start, demo)
except Exception as err:
    st.error(f"Could not load prices: {err}")
    st.stop()
if demo:
    st.info("Showing SIMULATED prices, not real market data.")

estimated, *_ = analysis.run(history, n_days=2, n_paths=1)
with st.sidebar:
    st.subheader("Model inputs")
    mu = st.slider("Drift (mu, yearly)", -0.5, 1.0, min(max(round(estimated.mu, 3), -0.5), 1.0), 0.005, format="%.3f",
                   help="Estimated from history. Drag to try your own assumption.")
    sigma = st.slider("Volatility (sigma, yearly)", 0.01, 1.5, min(max(round(estimated.sigma, 3), 0.01), 1.5), 0.005, format="%.3f")

params, paths, summary, tails = analysis.run(history, days, n_paths, int(seed), mu, sigma)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Today", f"${summary['Start price']:,.2f}")
c2.metric("Median outcome", f"${summary['Median final price']:,.2f}")
c3.metric("Chance of a loss", f"{summary['Chance of a loss']:.0%}")
c4.metric("95% Value at Risk", f"{summary['VaR 95%']:.0%}", help="In 95% of paths, the loss is smaller than this.")

st.pyplot(charts.fan_chart(paths, ticker, history, start_date=history.index[-1]), clear_figure=True)
st.pyplot(charts.final_price_histogram(paths, ticker), clear_figure=True)

left, right = st.columns(2)
with left:
    st.subheader("Risk summary")
    shown = {k: (f"${v:,.2f}" if "price" in k.lower() else f"{v:.1%}") for k, v in summary.items()}
    st.table(shown)
with right:
    st.subheader("Reality check: fat tails")
    st.table({k: (f"{v:.2f}" if "kurtosis" in k.lower() else f"{v:,.0f}") for k, v in tails.items()})
    st.caption("GBM assumes normal daily returns (excess kurtosis = 0). Real stocks usually have more extreme "
               "days than that, so the true 5th percentile is often worse than this model shows.")
