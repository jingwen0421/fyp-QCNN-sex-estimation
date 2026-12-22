"""CranioLab: sex estimation from orbital and nasal measurements with a quantum convolutional neural network.

Run with:  streamlit run app.py
Estimate is drawn by craniolab/explorer.py; Batch is in craniolab/pages. The Model ("p2") and Comparison ("p3")
pages were taken out of the app after user testing; adding them to PAGES and TABS brings them back.
Every result they show is read from the results folder."""

import streamlit as st

from craniolab import explorer
from craniolab.pages import batch_page
from craniolab.style import apply_style

st.set_page_config(page_title="CranioLab", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed")
apply_style()

PAGES = {"Estimate": "p1", "Batch": None}
TABS = {"Estimate": ("Estimate", ":material/straighten:"), "Batch": ("Batch estimate", ":material/table_rows:")}

for key in ("cleaned_data", "dataset_key", "batch"):
    st.session_state.setdefault(key, None)
st.session_state.setdefault("page", "Estimate")
if st.session_state.page not in PAGES:  # older sessions used different page names
    st.session_state.page = "Estimate"


def open_page(name):
    st.session_state.page = name


with st.container(key="cranio_nav"):
    brand, switch, chip = st.columns([1, 1.5, 1], gap="small", vertical_alignment="center")
    brand.markdown('<div class="cranio-brand"><span>◒</span>CranioLab</div>', unsafe_allow_html=True)
    with switch.container(key="cranio_switch", horizontal=True, gap=None):
        for name in PAGES:
            label, icon = TABS[name]
            st.button(label, icon=icon, key=f"nav_{name}", on_click=open_page, args=(name,), width="stretch",
                      type="primary" if st.session_state.page == name else "secondary")
    model = explorer.results.final_model()
    if model is not None:
        chip.markdown(f'<div class="cranio-chip">QCNN · {model.settings["parameters"]} parameters</div>', unsafe_allow_html=True)

page = PAGES[st.session_state.page]
if page:
    explorer.render(page)
else:
    batch_page.render()
