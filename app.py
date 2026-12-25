"""Interactive version of the simulator. Run it with:
    streamlit run app.py
"""
from datetime import date

import streamlit as st

import ui
from montecarlo import analysis, interactive
from montecarlo.data import demo_prices, load_prices

ACCENT = "#5B3FD0"
ui.setup("montecarlo", accent=ACCENT)

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Ticker", "AAPL").strip().upper()
    start = st.date_input("History starts", date(2015, 1, 1),
                          help="The model learns its drift and volatility from prices since this date.")
    days = st.slider("Trading days to simulate", 21, 756, 252, 21, help="252 trading days is about one year.")
    n_paths = st.select_slider("Number of paths", [1_000, 5_000, 10_000, 50_000, 100_000], value=10_000)
    seed = st.number_input("Random seed", value=42, step=1)
    demo = st.toggle("Use simulated demo prices", value=False,
                     help="Works offline. These are made-up prices, not market data.")

if not ticker:
    ui.sidebar_footer("montecarlo")
    st.info("Enter a ticker in the sidebar to run the simulation.")
    st.stop()


@st.cache_data(show_spinner="Downloading prices...")
def get_history(ticker, start, demo):
    if demo:
        return demo_prices([ticker], start=str(start))[ticker]
    return load_prices([ticker], start=str(start))[ticker]


try:
    history = get_history(ticker, start, demo)
except Exception as err:
    ui.sidebar_footer("montecarlo")
    st.error(f"Couldn't load prices for {ticker}: {err}. Check the ticker, or turn on demo prices in the sidebar.")
    st.stop()

estimated, *_ = analysis.run(history, n_days=2, n_paths=1)
with st.sidebar:
    st.subheader("Model inputs")
    mu = st.slider("Drift (mu, yearly)", -0.5, 1.0, min(max(round(estimated.mu, 3), -0.5), 1.0), 0.005, format="%.3f",
                   help="Estimated from history. Drag to try your own assumption.")
    sigma = st.slider("Volatility (sigma, yearly)", 0.01, 1.5, min(max(round(estimated.sigma, 3), 0.01), 1.5), 0.005,
                      format="%.3f", help="How much the price swings in a year. Also estimated from history.")
ui.sidebar_footer("montecarlo")

params, paths, summary, tails = analysis.run(history, days, n_paths, int(seed), mu, sigma)

# The answer first: the range, not a single guess.
months = round(days / 21)
horizon = f"{months} months" if months < 12 or months % 12 else f"{months // 12} year{'s' if months > 12 else ''}"
low, mid, high = (summary["5th percentile final price"], summary["Median final price"],
                  summary["95th percentile final price"])
ui.answer(
    f"In {horizon}, {ui.bold(ticker)} ends between {ui.bold('$' + format(low, ',.0f'))} "
    f"and {ui.bold('$' + format(high, ',.0f'))} "
    f"in 9 out of 10 simulated futures, starting from ${summary['Start price']:,.2f} today. "
    f"It finishes lower in {summary['Chance of a loss']:.0%} of them.",
    note=("Simulated demo prices, not real market data." if demo else
          "A model of what's plausible if the future moves like the past. Not a prediction."))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Today", f"${summary['Start price']:,.2f}", border=True)
c2.metric("Median outcome", f"${mid:,.2f}", f"{mid / summary['Start price'] - 1:+.1%}", border=True)
c3.metric("Chance of a loss", f"{summary['Chance of a loss']:.0%}", border=True)
c4.metric("95% VaR", f"{summary['VaR 95%']:.0%}", border=True,
          help="Value at Risk: in 95% of paths, the loss is smaller than this.")

with st.container(border=True):
    st.subheader(f"{n_paths:,} possible futures")
    ui.note(f"Black: the past year of real prices. Shaded: where 90% of paths fall each day. "
            f"Faint lines: {interactive.SAMPLE_PATHS} single paths. Hover for exact prices.")
    st.altair_chart(interactive.fan_chart(paths, history, ACCENT))

with st.container(border=True):
    st.subheader("Where the price ends up")
    st.altair_chart(interactive.final_price_histogram(paths, ACCENT))

left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("Risk summary")
    shown = {k: (f"${v:,.2f}" if "price" in k.lower() else f"{v:.1%}") for k, v in summary.items()}
    st.dataframe(shown, width="stretch", column_config={"_index": "Measure", "value": "Value"})
with right, st.container(border=True):
    st.subheader("Reality check: fat tails")
    st.dataframe({k: (f"{v:.2f}" if "kurtosis" in k.lower() else f"{v:,.0f}") for k, v in tails.items()},
                 width="stretch", column_config={"_index": "Measure", "value": "Value"})
    st.caption("GBM assumes normal daily returns (excess kurtosis = 0). Real stocks usually have more extreme "
               "days than that, so the true 5th percentile is often worse than this model shows.")

with st.expander("How it works"):
    st.markdown(
        """
- **Geometric Brownian motion (GBM)** is the textbook model for stock prices: each day's
  log return is random, drawn from a normal distribution with a fixed drift and volatility.
- **Drift (mu)** and **volatility (sigma)** are estimated from the price history you chose.
  You can drag them in the sidebar to try your own assumptions.
- NumPy draws every random day for every path at once (no Python loop), so 100,000 paths
  take about a second.
- **Value at Risk (95%)**: the loss that 95% of paths beat. **Expected shortfall**: the average
  loss in the worst 5%.
"""
    )
