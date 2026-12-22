"""Colours and CSS for CranioLab, kept in one place.

The Estimate, Model and Comparison pages carry their own styles in explorer.html; this file styles
the Streamlit parts (navigation bar and Dataset page) to match them."""

import streamlit as st

TEAL = "#0F766E"
INK = "#17433F"
MUTED = "#4B6B66"

CSS = """
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
html, body, [data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"], button, input, select, textarea {
    font-family: "Plus Jakarta Sans", -apple-system, sans-serif !important; }
[data-testid="stAppViewContainer"] { background: #F7FAF9; color: #17433F; }
[data-testid="stHeader"] { background: transparent; height: 0; min-height: 0; pointer-events: none; }  /* else its 60px box covers the tab buttons */
[data-testid="stSidebarCollapsedControl"], [data-testid="stToolbar"] { display: none; }
.block-container { max-width: 1340px; padding-top: 1rem; padding-bottom: 1rem; }
[data-testid="stElementContainer"]:has(iframe) { margin-top: -.4rem; }
/* Navigation bar: logo, one switch with a tab for each page, and the model */
.st-key-cranio_nav { border-bottom: 1px solid #D6E7E2; padding-bottom: .8rem; margin-bottom: .4rem; }
.st-key-cranio_nav [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; }
.st-key-cranio_nav [data-testid="stColumn"] { min-width: 0; }
.st-key-cranio_nav [data-testid="stMarkdownContainer"] { margin-bottom: 0; }
.st-key-cranio_switch { max-width: 25rem; margin: 0 auto; padding: .3rem; gap: .25rem; flex-wrap: nowrap; background: #E3EFEB; border-radius: 999px; }
.st-key-cranio_switch > * { flex: 1 1 0; min-width: 0; }
.st-key-cranio_switch button { border: 0; border-radius: 999px; white-space: nowrap; min-height: 2.5rem; background: transparent;
                               color: #4B6B66; transition: background .2s, color .2s, box-shadow .2s; }
.st-key-cranio_switch button p { font-weight: 700; }
.st-key-cranio_switch button:hover { background: #F7FAF9; color: #17433F; }
.st-key-cranio_switch button:focus-visible { outline: 3px solid #14B8A6; outline-offset: 2px; }
.st-key-cranio_switch button[kind="primary"], .st-key-cranio_switch button[kind="primary"]:hover { background: #0F766E; color: #FFFFFF; box-shadow: 0 2px 8px #0F766E40; }
@media (max-width: 1000px) { .st-key-cranio_nav [data-testid="stColumn"]:last-child, .st-key-cranio_nav [data-testid="stColumn"]:first-child { display: none; }
  .st-key-cranio_nav [data-testid="stColumn"] { flex: 1 1 auto !important; width: auto !important; }
  .st-key-cranio_switch { max-width: none; } }
.cranio-brand { display: flex; align-items: center; gap: .6rem; font-size: 1.25rem; font-weight: 800; color: #17433F; }
.cranio-brand span { width: 1.9rem; height: 1.9rem; border-radius: .55rem; background: #0F766E; color: #FFFFFF;
                     display: grid; place-items: center; font-size: 1rem; }
.cranio-chip { margin-left: auto; width: max-content; font-size: .82rem; border: 1px solid #D6E7E2; border-radius: 999px;
               padding: .25rem .8rem; background: #FFFFFF; color: #17433F; }
/* Streamlit widgets in the theme colours */
button[kind="primary"] { background: #0F766E; border-color: #0F766E; color: #FFFFFF; }
button[kind="primary"]:hover { background: #0B5F58; border-color: #0B5F58; color: #FFFFFF; }
button[kind="secondary"]:hover { border-color: #0F766E; color: #0F766E; }
button[data-variant="segmented_control"][data-selected="true"] { color: #17433F !important; border-color: #0F766E !important; background: #E8F5F1 !important; }
button[data-variant="segmented_control"]:hover { color: #0F766E; border-color: #0F766E; }
[data-testid="stMetric"] { padding: 1rem 1.15rem; background: #FFFFFF; border: 1px solid #D6E7E2; border-radius: 16px; }
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: #17433F; }
[data-testid="stFileUploaderDropzone"] { background: #EDF8F5; border: 1px dashed #8FC9BD; border-radius: 14px; padding: 1.15rem; }
[class*="st-key-cranio_inner"] { background: #FFFFFF; border-color: #D6E7E2 !important; border-radius: 16px; }
.st-key-cranio_inner_schema { background: #E8F5F1; }
h1, h2, h3, h4 { color: #17433F; letter-spacing: -.01em; font-family: "Plus Jakarta Sans", -apple-system, sans-serif !important; }
[data-testid="stHeaderActionElements"] { display: none; }
.cranio-kicker { font-size: .76rem; font-weight: 700; letter-spacing: .08em; color: #0F766E; }
.cranio-title { margin: .15rem 0 .5rem; font-size: clamp(1.5rem, 2.6vw, 2rem); }
.cranio-missing { color: #4B6B66; font-style: italic; }
.cranio-list { list-style: none; margin: .65rem 0 0; padding: 0; }
.cranio-list li small { color: #4B6B66; } .cranio-list li b { display: inline-grid; place-items: center; width: 1.5rem; height: 1.5rem;
  border-radius: .45rem; background: #0F766E; color: #FFFFFF; font-size: .8rem; margin-right: .5rem; } .cranio-list li.optional { color: #4B6B66; }
.cranio-list li { display: flex; justify-content: space-between; gap: .5rem; padding: .62rem 0; border-top: 1px solid #D6E7E2; font-size: .9rem; }
.cranio-table-wrap { overflow-x: auto; background: white; border: 1px solid #D6E7E2; border-radius: 12px; }
.cranio-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
.cranio-table th, .cranio-table td { padding: .66rem .75rem; text-align: right; white-space: nowrap; border-bottom: 1px solid #E3EFEB; }
.cranio-table thead th { background: #F0F8F6; color: #17433F; font-weight: 600; }
.cranio-table thead tr:first-child th { background: #E5F3EF; text-align: center; }
.cranio-table td { font-variant-numeric: tabular-nums; }
.cranio-table tbody tr:nth-child(even) { background: #F8FCFB; }
.cranio-table tbody td:first-child { text-align: left; font-weight: 600; }
[data-testid="stTabs"] [role="tablist"] { gap: .5rem; flex-wrap: wrap; padding: .15rem .15rem .55rem; }
[data-testid="stTabs"] [role="tab"] { min-height: 2.5rem; padding: .4rem .95rem; border: 1px solid #D6E7E2;
                                      border-radius: 10px; background: #FFFFFF; color: #4B6B66; font-weight: 600; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: #E8F5F1; border-color: #8FC9BD; color: #17433F; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }
</style>
"""


def apply_style():
    # No blank lines inside CSS: Markdown would end the HTML block there and print the rest as text.
    st.markdown(CSS, unsafe_allow_html=True)


def missing(notebook):
    st.markdown(f'<p class="cranio-missing">Run notebook {notebook} to see this.</p>', unsafe_allow_html=True)
