"""Overview page: a summary of the final results. Uploading happens only on the Dataset page."""

from html import escape

import streamlit as st

from craniolab import results
from craniolab.measurements import LABELS
from craniolab.style import page_heading


def render():
    page_heading("Craniofacial workspace", "ORBITAL + NASAL MORPHOMETRICS")
    st.markdown('<div class="cranio-rule">Research overview</div>', unsafe_allow_html=True)
    st.markdown(overview_panels(results.comparison(), results.final_model()), unsafe_allow_html=True)


def accuracy_bars(compared):
    if compared is None:
        return '<p class="cranio-missing">Run notebook 28 to see the final results.</p>'
    bars = []
    for model, row in compared.models.iterrows():
        highlight = "cranio-highlight" if model == compared.final else ""
        bars.append(f'<div class="cranio-bar"><span>{escape(row["Display name"])}</span>'
                    f'<div class="cranio-track" aria-hidden="true"><span class="{highlight}" '
                    f'style="width:{100 * row["Accuracy"]:.1f}%"></span></div><b>{row["Accuracy"]:.1%}</b></div>')
    return "".join(bars) + f'<p style="font-size:.78rem;color:#4B6B66">Mean over {compared.test_folds}.</p>'


def overview_panels(compared, model):
    used = f"{len(model.inputs)} used by the final QCNN" if model is not None else "final QCNN not saved"
    groups = compared.groups["Ethnicity"].nunique() if compared is not None else 0
    live = (f"{compared.name(compared.final)} · {model.settings['parameters']} parameters"
            if model is not None and compared is not None else "Run notebook 27")
    return f"""
<div class="cranio-pair">
    <section class="cranio-panel cranio-mint">
        <h3>Test accuracy</h3>
        {accuracy_bars(compared)}
    </section>
    <section class="cranio-panel">
        <h3>Readiness</h3>
        <ul class="cranio-list">
            <li>Model results<b>{"Saved" if compared is not None else "Missing"}</b></li>
            <li>Live prediction<b>{escape(live)}</b></li>
        </ul>
    </section>
</div>
<div class="cranio-summary">
    <section class="cranio-panel"><h3>Models compared</h3><p>{len(compared.models) if compared is not None else 0} on the same test folds</p></section>
    <section class="cranio-panel"><h3>Inputs</h3><p>{len(LABELS)} measurements recorded, {used}</p></section>
    <section class="cranio-panel"><h3>Ethnicity</h3><p>{groups} groups evaluated; not a model input</p></section>
</div>"""
