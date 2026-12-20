"""The shared look of the three finance apps (Sharpe ratio dashboard, efficient
frontier optimizer, Monte Carlo simulator), so they read as one set.

Colors and fonts live in .streamlit/config.toml. This file adds the few things the
theme can't do: the answer-first headline, number alignment, and the sidebar links."""
import html

import streamlit as st

INK = "#172033"       # main text and the sidebar
SLATE = "#5B6578"     # secondary text, benchmark lines
RULE = "#DCE1E8"      # borders and gridlines
LOSS = "#C2554A"      # anything below where you started

SITE = "https://yuryshirokov.vercel.app"
APPS = {
    "sharpe": ("Sharpe Ratio Dashboard", "https://yshirokov-sharpe-ratio.streamlit.app",
               "https://github.com/yshirokov05/sharpe-ratio-dashboard",
               "Rank stocks by return per unit of risk"),
    "frontier": ("Efficient Frontier Optimizer", "https://yshirokov-efficient-frontier.streamlit.app",
                 "https://github.com/yshirokov05/efficient-frontier-optimizer",
                 "Find the mix of assets with the best Sharpe ratio"),
    "montecarlo": ("Monte Carlo Price Simulator", "https://yshirokov-monte-carlo.streamlit.app",
                   "https://github.com/yshirokov05/monte-carlo-gbm-simulator",
                   "See the whole range of future prices"),
}

_CSS = """
<style>
:root { --accent: %(accent)s; }
.block-container { max-width: 1160px; padding-top: 2.6rem; }
/* Line numbers up in columns so they're easy to compare. */
.stApp { font-variant-numeric: tabular-nums; }
h1 { letter-spacing: -0.01em; }
.answer {
  font-family: "Source Serif 4", Georgia, serif;
  font-size: 1.5rem; line-height: 1.42; color: %(ink)s;
  max-width: 44rem; margin: 0.2rem 0 1.8rem;
  padding-left: 1.1rem; border-left: 3px solid var(--accent);
}
.answer b { font-weight: 600; }
.answer small { display: block; margin-top: 0.5rem; font-family: inherit;
  font-size: 0.95rem; color: %(slate)s; }
[data-testid="stMetric"] { background: #FFFFFF; }
[data-testid="stMetricLabel"] p { color: %(slate)s; font-size: 0.86rem; }
.chart-note { color: %(slate)s; font-size: 0.86rem; margin: -0.4rem 0 0.2rem; }
[data-testid="stSidebar"] a.set-link, [data-testid="stSidebar"] a.set-link:visited { display: block; margin: 0 0 0.9rem; line-height: 1.35; text-decoration: none !important; }
[data-testid="stSidebar"] a.set-link span { display: block; font-size: 0.82rem; color: #AEB7C8; }
.set-link:hover strong { text-decoration: underline; }
.byline { font-size: 0.82rem; opacity: 0.8; margin-top: 1.2rem; }
@media (max-width: 640px) { .answer { font-size: 1.22rem; } }
</style>
"""


def setup(app_key, accent):
    title = APPS[app_key][0]
    st.set_page_config(page_title=title, layout="wide")
    st.markdown(_CSS % {"accent": accent, "ink": INK, "slate": SLATE}, unsafe_allow_html=True)
    st.title(title)


def answer(sentence_html, note=None):
    """The result in one plain sentence, right under the title. Values must already
    be escaped/formatted; `note` is a short qualifier shown underneath."""
    extra = f"<small>{html.escape(note)}</small>" if note else ""
    st.markdown(f'<div class="answer">{sentence_html}{extra}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<p class="chart-note">{html.escape(text)}</p>', unsafe_allow_html=True)


def sidebar_footer(app_key):
    """Links to the other two apps, the source code and the author."""
    with st.sidebar:
        st.divider()
        st.subheader("Part of a set of three")
        links = "".join(
            f'<a class="set-link" href="{url}" target="_blank"><strong>{name}</strong>'
            f"<span>{blurb}</span></a>"
            for key, (name, url, _, blurb) in APPS.items() if key != app_key)
        st.markdown(links, unsafe_allow_html=True)
        repo = APPS[app_key][2]
        st.markdown(f'<p class="byline"><a href="{repo}" target="_blank">Source code on GitHub</a><br>'
                    f'Built by <a href="{SITE}" target="_blank">Yury Shirokov</a></p>',
                    unsafe_allow_html=True)


def bold(text):
    return f"<b>{html.escape(str(text))}</b>"
