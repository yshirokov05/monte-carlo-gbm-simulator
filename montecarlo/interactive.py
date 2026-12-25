"""Interactive charts for the Streamlit app, built with Altair (it ships with
Streamlit, so there's nothing extra to install). Hover to read exact prices.
make_charts.py still uses the matplotlib versions in charts.py for the README images."""
import altair as alt
import numpy as np
import pandas as pd

from .gbm import percentile_bands

INK, SLATE, LOSS = "#172033", "#5B6578", "#C2554A"
SAMPLE_PATHS = 30  # a few individual futures, drawn faintly, to show what one path looks like


def fan_chart(paths, history, accent):
    """The past year of real prices, then the simulated future: a shaded 5th-95th
    percentile band, the median path and a handful of individual paths."""
    n_days = paths.shape[0] - 1
    future = pd.bdate_range(history.index[-1], periods=n_days + 1)
    bands = percentile_bands(paths).assign(Date=future)

    past = history.iloc[-252:].rename("Price").rename_axis("Date").reset_index()
    sample = pd.DataFrame(paths[:, :SAMPLE_PATHS], index=future).rename_axis("Date").reset_index() \
        .melt("Date", var_name="Path", value_name="Price")

    x = alt.X("Date:T", title=None, axis=alt.Axis(format="%b %Y", tickCount=8))
    money = alt.Axis(format="$,.0f")
    hover = alt.selection_point(fields=["Date"], nearest=True, on="pointerover", empty=False)

    band = alt.Chart(bands).mark_area(color=accent, opacity=0.14).encode(
        x=x, y=alt.Y("p5:Q", title=None, axis=money, scale=alt.Scale(zero=False)), y2="p95:Q")
    paths_layer = alt.Chart(sample).mark_line(color=accent, opacity=0.18, strokeWidth=0.8).encode(
        x=x, y="Price:Q", detail="Path:N")
    edges = alt.Chart(bands).transform_fold(["p5", "p95"], as_=["Band", "Price"]).mark_line(
        color=accent, strokeWidth=1.3, strokeDash=[5, 4]).encode(x=x, y="Price:Q", detail="Band:N")
    median = alt.Chart(bands).mark_line(color=accent, strokeWidth=2.6).encode(x=x, y="p50:Q")
    actual = alt.Chart(past).mark_line(color=INK, strokeWidth=1.8).encode(x=x, y="Price:Q")
    rule = alt.Chart(bands).mark_rule(color=SLATE).encode(
        x=x, opacity=alt.condition(hover, alt.value(0.6), alt.value(0)),
        tooltip=[alt.Tooltip("Date:T", format="%b %d, %Y"),
                 alt.Tooltip("p95:Q", title="95th percentile", format="$,.2f"),
                 alt.Tooltip("p50:Q", title="Median", format="$,.2f"),
                 alt.Tooltip("p5:Q", title="5th percentile", format="$,.2f")]).add_params(hover)

    # Name the three lines at their right end.
    last = bands.iloc[[-1]].melt("Date", value_vars=["p95", "p50", "p5"], var_name="Line", value_name="Price")
    last["Label"] = last["Line"].map({"p95": "95th", "p50": "Median", "p5": "5th"}) + \
        last["Price"].map(lambda v: f"  ${v:,.0f}")
    labels = alt.Chart(last).mark_text(align="left", dx=6, fontSize=12, color=INK).encode(
        x=x, y="Price:Q", text="Label:N")
    today = alt.Chart(pd.DataFrame({"Date": [future[0]]})).mark_rule(color=SLATE, strokeDash=[2, 3]).encode(x=x)

    return (alt.layer(band, paths_layer, edges, actual, today, median, rule, labels)
            .properties(height=440, padding={"left": 8, "top": 8, "right": 90, "bottom": 4}))


def final_price_histogram(paths, accent, bins=70):
    """Where the price ends up across all paths. Bars below today's price are red."""
    final = paths[-1]
    start = float(paths[0, 0])
    # The long right tail of a few lucky paths would squash everything else, so the
    # x axis stops at the 99.5th percentile (those few paths are left off the chart).
    counts, edges = np.histogram(final, bins=bins, range=(final.min(), np.percentile(final, 99.5)))
    data = pd.DataFrame({"From": edges[:-1], "To": edges[1:], "Paths": counts})
    data["Share"] = data["Paths"] / len(final)
    data["Side"] = np.where(data["To"] <= start, "Below today", "Above today")

    x = alt.X("From:Q", title="Price at the end", axis=alt.Axis(format="$,.0f"))
    bars = alt.Chart(data).mark_bar(binSpacing=1).encode(
        x=x, x2="To:Q", y=alt.Y("Paths:Q", title="Number of paths"), y2=alt.datum(0),
        color=alt.Color("Side:N", scale=alt.Scale(domain=["Below today", "Above today"], range=[LOSS, accent]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("From:Q", title="From", format="$,.2f"), alt.Tooltip("To:Q", title="To", format="$,.2f"),
                 alt.Tooltip("Share:Q", title="Share of paths", format=".1%")])
    marks = pd.DataFrame({"Price": [start, float(np.median(final))], "Name": ["Today", "Median"]})
    marks["Label"] = marks["Name"] + marks["Price"].map(lambda v: f" ${v:,.0f}")
    rules = alt.Chart(marks).mark_rule(color=INK, strokeWidth=1.5).encode(
        x="Price:Q", strokeDash=alt.condition(alt.datum.Name == "Today", alt.value([1, 0]), alt.value([5, 4])))
    # Today's label sits left of its line and the median's right of it, so they never collide.
    names = alt.layer(*[
        alt.Chart(marks[marks["Name"] == name]).mark_text(
            fontSize=12, color=INK, baseline="top", align=align, dx=dx).encode(
            x="Price:Q", y=alt.value(2 if name == "Today" else 18), text="Label:N")
        for name, align, dx in [("Today", "right", -6), ("Median", "left", 6)]])
    return alt.layer(bars, rules, names).properties(height=320, padding={"left": 8, "top": 8, "right": 8, "bottom": 4})
