# Monte Carlo Price Simulator

**[Open the live app](https://yshirokov-monte-carlo.streamlit.app)** (hosted free on Streamlit Community Cloud; it may take a few seconds to wake up)

A single price forecast ("AAPL will be at $250 next year") is close to meaningless, because nobody knows the path a stock will take. This project simulates **10,000 possible futures** instead and shows the whole distribution: the median outcome, a bad-case 5th percentile and a good-case 95th percentile.

It uses **geometric Brownian motion (GBM)**, the standard textbook model for stock prices and the same assumption behind the Black-Scholes option pricing formula. The simulation is fully vectorized in NumPy: all 2.5 million daily steps (10,000 paths × 252 days) are generated in one array operation, with no Python loop.

![Fan chart of simulated paths](images/fan_chart.png)
![Distribution of final prices](images/final_prices.png)

The risk numbers behind these charts (chance of a loss, Value at Risk, expected shortfall) are in [`images/summary.csv`](images/summary.csv).

## How to run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/yshirokov05/monte-carlo-gbm-simulator.git
cd monte-carlo-gbm-simulator
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Interactive app** (opens in your browser, with sliders for drift and volatility):

```bash
streamlit run app.py
```

**Save the charts and a risk summary** to `images/`:

```bash
python make_charts.py
python make_charts.py --ticker NVDA --days 126 --paths 50000
python make_charts.py --ticker SPY --sigma 0.25     # try your own volatility
python make_charts.py --demo                        # offline, with simulated prices
```

**Run the tests:**

```bash
pytest
```

## How it works

1. **History.** Daily adjusted closing prices from Yahoo Finance (via [`yfinance`](https://github.com/ranaroussi/yfinance)), from 2015 by default.
2. **Estimate the inputs.** From daily log returns, volatility σ = standard deviation × √252, and drift μ = average × 252 + σ²/2.
3. **Simulate.** Each simulated day's log return is

   (μ − σ²/2)·Δt + σ·√Δt·Z, where Z is a standard normal random number and Δt = 1/252.

   A 252 × 10,000 array of Z values is drawn at once, `cumsum` adds the daily returns down each path, and `exp` turns them into prices. Working in log returns keeps prices positive.
4. **Summarize.** For each future day, take the 5th, 50th and 95th percentile across all paths. On the last day, report the chance of ending below today's price, the 95% **Value at Risk** (the loss you'd beat in 95% of outcomes) and the 95% **expected shortfall** (the average loss in the worst 5%).

The `−σ²/2` term is why the median path drifts below the average: a few huge winners pull the average up, while the typical path does worse. The tests check both against their formulas, S₀·e^(μT) for the mean and S₀·e^((μ−σ²/2)T) for the median.

The math is in [`montecarlo/gbm.py`](montecarlo/gbm.py), tested in [`tests/test_gbm.py`](tests/test_gbm.py).

## The big caveat: real markets have fat tails

GBM assumes daily returns follow a normal (bell curve) distribution. Real stock returns don't. Crashes and spikes happen far more often than a bell curve predicts. Under a normal distribution, a move bigger than 3 standard deviations should happen about 0.27% of the time, roughly once every 18 months of trading. Real stocks see them several times as often.

The script measures this for the ticker you pick. It prints the **excess kurtosis** of the real returns (0 for a normal distribution, usually well above 0 for stocks) and counts the actual days beyond 3 standard deviations against what a normal distribution would expect. So read the 5th percentile here as optimistic: the real bad case is probably worse. GBM also holds volatility constant, while real volatility clusters (calm stretches, then turbulent ones).

Natural next steps would be Student-t shocks for fatter tails, a GARCH model for changing volatility, or bootstrapping from actual historical returns.

## Project layout

```
app.py                    Streamlit app
make_charts.py            command-line script that saves charts + summary.csv
montecarlo/
    data.py               downloads prices (or makes simulated demo prices)
    gbm.py                parameter estimates, vectorized simulation, risk numbers, tail check
    analysis.py           runs every step
    charts.py             matplotlib charts
tests/test_gbm.py         unit tests
.github/workflows/        runs the tests on every push; "Update charts" refreshes images/
```

This is an analysis and learning tool, not investment advice.

## About this project

Built with the help of Claude (Anthropic's AI assistant) as a learning project in quantitative finance.
