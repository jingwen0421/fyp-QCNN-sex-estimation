"""Colours and CSS for CranioLab, kept in one place."""

import streamlit as st

TEAL = "#0F766E"
MID = "#478B78"
PALE = "#A9D5CB"
INK = "#17433F"
MUTED = "#4B6B66"
FEMALE = "#B45309"

CSS = """
<style>
[data-testid="stAppViewContainer"] { background: #F7FAF9; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebarCollapsedControl"] { display: none; }
.block-container { max-width: 1280px; padding-top: 2.3rem; padding-bottom: 2rem; }

[data-testid="stMetric"] { padding: 1rem 1.15rem; background: #FFFFFF; border: 1px solid #DCECE8; border-radius: 14px; }
[data-testid="stMetricLabel"], [data-testid="stMetricValue"] { color: #17433F; }
[data-testid="stFileUploaderDropzone"] { background: #EDF8F5; border: 1px dashed #8FC9BD; border-radius: 14px; padding: 1.15rem; }

.st-key-cranio_nav { border-bottom: 1px solid #D6E7E2; padding-bottom: .65rem; }
.st-key-cranio_nav [data-testid="stHorizontalBlock"] { align-items: center; flex-wrap: wrap; }
.st-key-cranio_nav [data-testid="stColumn"] { min-width: max-content; }
.st-key-cranio_nav button { border: none; white-space: nowrap; }
.st-key-cranio_nav button[kind="primary"] { background: #E5F3EF; color: #17433F; }

.cranio-brand { font-size: 1.3rem; font-weight: 700; color: #17433F; }
.cranio-kicker { font-size: .76rem; letter-spacing: .08em; color: #0F766E; }
.cranio-title { margin: .15rem 0 .5rem; font-size: clamp(1.65rem, 3vw, 2.25rem); }
.cranio-rule { border-bottom: 1px solid #D6E7E2; padding: .15rem 0 .55rem; margin: .2rem 0 .85rem; }
.cranio-q { font-size: 1.15rem; font-weight: 600; color: #17433F; margin: 0; }
.cranio-a { font-size: .95rem; color: #4B6B66; margin: .15rem 0 .6rem; }
.cranio-missing { color: #4B6B66; font-style: italic; }

[class*="st-key-cranio_inner"] { background: #FFFFFF; border-color: #D6E7E2; border-radius: 14px; }
.st-key-cranio_inner_schema, .st-key-cranio_inner_result { background: #E8F5F1; }

.cranio-panel { background: white; border: 1px solid #D6E7E2; border-radius: 14px; padding: 1rem; }
.cranio-panel h3 { font-size: 1.05rem; margin: 0 0 .55rem; padding: 0; }
.cranio-panel p { margin: 0; }
.cranio-mint { background: #E4F3EE; }
.cranio-pair { display: grid; grid-template-columns: 1.8fr 1fr; gap: .7rem; }
.cranio-summary { display: grid; grid-template-columns: repeat(3, 1fr); gap: .7rem; margin-top: .7rem; }
.cranio-list { list-style: none; margin: .65rem 0 0; padding: 0; }
.cranio-list li { display: flex; justify-content: space-between; gap: .5rem; padding: .62rem 0; border-top: 1px solid #D6E7E2; font-size: .9rem; }
.cranio-list b { font-weight: 500; text-align: right; }
.cranio-bar { display: grid; grid-template-columns: 8.5rem minmax(0,1fr) 3.6rem; gap: .55rem; align-items: center; margin: .55rem 0; font-size: .8rem; }
.cranio-track { height: .48rem; border-radius: 20px; background: white; overflow: hidden; }
.cranio-track span { display: block; height: 100%; background: #A9D5CB; border-radius: 20px; }
.cranio-track .cranio-highlight { background: #0F766E; }
.cranio-bar b { text-align: right; }

.cranio-table-wrap { overflow-x: auto; background: white; border: 1px solid #D6E7E2; border-radius: 12px; }
.cranio-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
.cranio-table th, .cranio-table td { padding: .66rem .75rem; text-align: right; white-space: nowrap; border-bottom: 1px solid #E3EFEB; }
.cranio-table thead th { background: #F0F8F6; color: #17433F; font-weight: 600; }
.cranio-table thead tr:first-child th { background: #E5F3EF; text-align: center; }
.cranio-table td { font-variant-numeric: tabular-nums; }
.cranio-table tbody tr:nth-child(even) { background: #F8FCFB; }
.cranio-table tbody td:first-child { text-align: left; font-weight: 600; }

/* Timeline of the project's notebooks */
.cranio-timeline { list-style: none; margin: .4rem 0 0; padding: 0; }
.cranio-timeline li { display: grid; grid-template-columns: 1.4rem 5.2rem minmax(0,1fr) auto; gap: .7rem; align-items: start;
                      padding: .55rem 0; border-top: 1px solid #E3EFEB; position: relative; }
.cranio-timeline li:first-child { border-top: 0; }
.cranio-dot { width: .95rem; height: .95rem; border-radius: 50%; margin-top: .2rem; border: 2px solid #5DCAA5; background: white; }
.cranio-dot.kept { background: #5DCAA5; }
.cranio-dot.milestone { background: #0F766E; border-color: #0F766E; width: 1.1rem; height: 1.1rem; margin-top: .1rem; }
.cranio-when { font-size: .78rem; color: #4B6B66; padding-top: .15rem; }
.cranio-step b { display: block; font-size: .95rem; color: #17433F; }
.cranio-step span { display: block; font-size: .84rem; color: #4B6B66; line-height: 1.4; }
.cranio-score { font-size: 1.05rem; font-weight: 650; color: #0F766E; text-align: right; white-space: nowrap; }
.cranio-legend { font-size: .78rem; color: #4B6B66; margin-top: .5rem; }

/* Prediction result */
.cranio-output { font-size: 2.1rem; font-weight: 700; line-height: 1.2; margin: .2rem 0 .1rem; color: #0F766E; }
.cranio-output.female { color: #B45309; }
.cranio-lean { position: relative; height: .7rem; border-radius: 6px; margin: 1.1rem 0 .3rem;
               background: linear-gradient(90deg, #F5C4B3, #EEF6F3 50%, #9FE1CB); }
.cranio-lean i { position: absolute; top: -.35rem; width: 4px; height: 1.4rem; margin-left: -2px; border-radius: 2px; background: #17433F; }
.cranio-lean em { position: absolute; left: 50%; top: -.2rem; width: 1px; height: 1.1rem; background: #4B6B66; }
.cranio-ends { display: flex; justify-content: space-between; font-size: .75rem; color: #4B6B66; }
.cranio-influence { display: grid; grid-template-columns: 7.5rem minmax(0,1fr) 3rem; gap: .5rem; align-items: center; font-size: .82rem; margin: .4rem 0; }
.cranio-influence .track { position: relative; height: .5rem; background: #F0F6F4; border-radius: 4px; }
.cranio-influence .track:after { content: ""; position: absolute; left: 50%; top: -.15rem; width: 1px; height: .8rem; background: #4B6B66; }
.cranio-influence i { position: absolute; top: 0; height: .5rem; border-radius: 4px; }
.cranio-influence b { font-weight: 500; text-align: right; font-variant-numeric: tabular-nums; }
.cranio-note { background: #F0F8F6; border-radius: 10px; padding: .7rem .85rem; font-size: .88rem; margin-top: .8rem; color: #17433F; }
.cranio-skull { max-width: 300px; margin: 0 auto .4rem; display: block; }

[data-testid="stTabs"] [role="tablist"] { gap: .5rem; flex-wrap: wrap; padding: .15rem .15rem .55rem; }
[data-testid="stTabs"] [role="tab"] { min-height: 2.65rem; padding: .4rem .95rem; border: 1px solid #D6E7E2;
                                      border-radius: 9px; background: #FFFFFF; color: #17433F; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { background: #DFF2EC; border-color: #8FC9BD; color: #0F665F; font-weight: 600; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display: none; }

@media (max-width: 950px) {
    .cranio-pair { grid-template-columns: 1fr; }
    .cranio-timeline li { grid-template-columns: 1.4rem minmax(0,1fr) auto; }
    .cranio-when { display: none; }
}
@media (max-width: 560px) { .cranio-summary { grid-template-columns: 1fr; } }
</style>
"""


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def page_heading(title, label):
    st.markdown(f'<div class="cranio-kicker">{label}</div><h1 class="cranio-title">{title}</h1>',
                unsafe_allow_html=True)


def question(title, answer):
    """A section heading phrased as a question, with a one-line answer under it (answer may contain HTML)."""
    st.markdown(f'<p class="cranio-q">{title}</p><p class="cranio-a">{answer}</p>', unsafe_allow_html=True)


def missing(notebook):
    st.markdown(f'<p class="cranio-missing">Run notebook {notebook} to see this.</p>', unsafe_allow_html=True)
