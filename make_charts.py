"""Simulate future price paths for one ticker and save the charts.

Examples:
    python make_charts.py
    python make_charts.py --ticker NVDA --days 126 --paths 50000
    python make_charts.py --ticker SPY --sigma 0.25   # try a different volatility
    python make_charts.py --demo                      # offline, with simulated prices
"""
import argparse
from pathlib import Path

import pandas as pd

from montecarlo import analysis, charts
from montecarlo.data import demo_prices, load_prices


def main():
    parser = argparse.ArgumentParser(description="Monte Carlo GBM simulator: save charts and a risk summary.")
    parser.add_argument("--ticker", default="AAPL", help="stock or ETF to simulate")
    parser.add_argument("--start", default="2015-01-01", help="start of the history used to estimate mu and sigma")
    parser.add_argument("--days", type=int, default=252, help="trading days to simulate (252 = about a year)")
    parser.add_argument("--paths", type=int, default=10_000, help="number of simulated paths")
    parser.add_argument("--seed", type=int, default=42, help="random seed, for repeatable results")
    parser.add_argument("--mu", type=float, default=None, help="override the yearly drift, e.g. 0.08")
    parser.add_argument("--sigma", type=float, default=None, help="override the yearly volatility, e.g. 0.30")
    parser.add_argument("--out", default="images", help="folder for the PNGs and CSVs")
    parser.add_argument("--demo", action="store_true", help="use simulated prices (no internet needed)")
    args = parser.parse_args()

    ticker = args.ticker.upper()
    if args.demo:
        history = demo_prices([ticker], start=args.start, end="2024-12-31")[ticker]
    else:
        history = load_prices([ticker], start=args.start)[ticker]

    params, paths, summary, tails = analysis.run(history, args.days, args.paths, args.seed, args.mu, args.sigma)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    charts.fan_chart(paths, ticker, history, start_date=history.index[-1]).savefig(out / "fan_chart.png", dpi=150)
    charts.final_price_histogram(paths, ticker).savefig(out / "final_prices.png", dpi=150)
    pd.concat([summary, tails]).to_csv(out / "summary.csv", header=["value"])

    source = "SIMULATED demo prices" if args.demo else "Yahoo Finance prices"
    print(f"{ticker}: {source}, history {history.index[0].date()} to {history.index[-1].date()}")
    print(f"{args.paths:,} paths x {args.days} trading days\n")
    for name, value in summary.items():
        if "price" in name.lower():
            print(f"  {name:32s} ${value:,.2f}")
        else:
            print(f"  {name:32s} {value:.1%}")
    print("\nReality check on GBM's normal-returns assumption:")
    for name, value in tails.items():
        shown = f"{value:,.2f}" if "kurtosis" in name.lower() else f"{value:,.0f}"
        print(f"  {name:46s} {shown}")
    print(f"\nSaved charts and summary.csv to {out}/")


if __name__ == "__main__":
    main()
