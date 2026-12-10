"""CranioLab: sex estimation from orbital and nasal measurements with a quantum convolutional neural network.

Run with:  streamlit run app.py
Estimate, Model and Comparison are drawn by craniolab/explorer.py; Batch is in craniolab/pages.
Every result they show is read from the results folder."""

import streamlit as st

from craniolab import explorer
from craniolab.pages import batch_page
from craniolab.style import apply_style

st.set_page_config(page_title="CranioLab", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed")
apply_style()

PAGES = {"Estimate": "p1", "Model": "p2", "Comparison": "p3", "Batch": None}

for key in ("cleaned_data", "dataset_key", "batch"):
    st.session_state.setdefault(key, None)
st.session_state.setdefault("page", "Estimate")
if st.session_state.page not in PAGES:  # older sessions used different page names
    st.session_state.page = "Estimate"


def open_page(name):
    st.session_state.page = name


with st.container(key="cranio_nav"):
    brand, *tabs, chip = st.columns([2.2, 1, .9, 1.2, 1, 1.8], gap="small", vertical_alignment="center")
    brand.markdown('<div class="cranio-brand"><span>◒</span>CranioLab</div>', unsafe_allow_html=True)
    for number, (tab, name) in enumerate(zip(tabs, PAGES), start=1):
        tab.button(f"{number} · {name}", key=f"nav_{name}", on_click=open_page, args=(name,), width="stretch",
                   type="primary" if st.session_state.page == name else "secondary")
    model = explorer.results.final_model()
    if model is not None:
        chip.markdown(f'<div class="cranio-chip">QCNN · {model.settings["parameters"]} parameters</div>', unsafe_allow_html=True)

page = PAGES[st.session_state.page]
if page:
    explorer.render(page)
else:
    batch_page.render()
