"""Charts, built with matplotlib. Used by make_charts.py and the Streamlit app."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .gbm import percentile_bands

TEXT, MUTED = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def fan_chart(paths, ticker, history=None, n_sample_paths=60, start_date=None):
    """A sample of simulated paths with the 5th, 50th and 95th percentile paths on top.
    If `history` (a price Series) is given, the past year is drawn to the left."""
    n_days = paths.shape[0] - 1
    start = pd.Timestamp(start_date) if start_date is not None else pd.Timestamp.today().normalize()
    future = pd.bdate_range(start, periods=n_days + 1)
    bands = percentile_bands(paths)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    if history is not None:
        recent = history.iloc[-252:]
        ax.plot(recent.index, recent.values, color=TEXT, linewidth=1.6, label="Actual price")
    sample = paths[:, :n_sample_paths]
    ax.plot(future, sample, color=BLUE, alpha=0.12, linewidth=0.8)
    ax.fill_between(future, bands["p5"], bands["p95"], color=BLUE, alpha=0.12, linewidth=0,
                    label="5th to 95th percentile")
    for col, name, style in [("p95", "95th percentile", "--"), ("p50", "Median (50th)", "-"),
                             ("p5", "5th percentile", "--")]:
        ax.plot(future, bands[col], color=ORANGE if col == "p50" else BLUE, linewidth=2,
                linestyle=style, label=name)
        ax.annotate(f"{name}: ${bands[col].iloc[-1]:,.0f}", (future[-1], bands[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8,
                    color=TEXT, annotation_clip=False)
    ax.yaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    _style(ax, f"{ticker}: {paths.shape[1]:,} simulated price paths over {n_days} trading days")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.margins(x=0.01)
    fig.tight_layout(rect=(0, 0, 0.84, 1))
    return fig


def final_price_histogram(paths, ticker):
    """Distribution of where the price ends up, with the start price and percentiles marked."""
    final = paths[-1]
    start = paths[0, 0]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.hist(final, bins=80, color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.4)
    # The marker lines are named in the legend (not next to the lines) so labels never overlap.
    ax.axvline(start, color=TEXT, linewidth=1.4, label=f"Today: ${start:,.0f}")
    ax.axvline(np.percentile(final, 5), color=MUTED, linewidth=1.8, linestyle="--",
               label=f"5th percentile: ${np.percentile(final, 5):,.0f}")
    ax.axvline(np.median(final), color=ORANGE, linewidth=2,
               label=f"Median: ${np.median(final):,.0f}")
    ax.axvline(np.percentile(final, 95), color=MUTED, linewidth=1.8, linestyle=":",
               label=f"95th percentile: ${np.percentile(final, 95):,.0f}")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.xaxis.set_major_formatter(lambda v, _: f"${v:,.0f}")
    ax.set_ylabel("Number of paths", color=MUTED)
    _style(ax, f"{ticker}: where the price ends up")
    fig.tight_layout()
    return fig
