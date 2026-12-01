"""CranioLab: sex estimation from orbital and nasal measurements with a quantum convolutional neural network.

Run with:  streamlit run app.py
The pages live in craniolab/pages; every result they show is read from the results folder."""

import streamlit as st

from craniolab.pages import dataset_page, estimation, evaluation, overview
from craniolab.style import apply_style

st.set_page_config(page_title="CranioLab", page_icon="🧬", layout="wide", initial_sidebar_state="collapsed")
apply_style()

PAGES = {"Overview": overview, "Dataset": dataset_page, "Sex estimation": estimation, "Evaluation": evaluation}

for key in ("cleaned_data", "prediction", "dataset_key"):
    st.session_state.setdefault(key, None)
st.session_state.setdefault("page", "Overview")
if st.session_state.page not in PAGES:  # older sessions used different page names
    st.session_state.page = "Overview"


def open_page(name):
    st.session_state.page = name


with st.container(key="cranio_nav"):
    brand, *tabs = st.columns([2.4, 1, .9, 1.3, 1], gap="small")
    brand.markdown('<div class="cranio-brand">◒ CranioLab</div>', unsafe_allow_html=True)
    for tab, name in zip(tabs, PAGES):
        tab.button(name, key=f"nav_{name}", on_click=open_page, args=(name,), width="stretch",
                   type="primary" if st.session_state.page == name else "secondary")

PAGES[st.session_state.page].render()
