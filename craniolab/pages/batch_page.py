"""Batch page: upload a measurement file and estimate the sex of every case in it with the final QCNN."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from craniolab import results
from craniolab.batch import SIDES, estimate_file
from craniolab.measurements import read_upload
from craniolab.style import missing

LETTERS = "ABCD"
AVERAGE = "average of right and left"
# Kept with the page that uses them, so the page never shows without its styles.
CSS = """<style>
.st-key-cranio_inner_upload h4 { padding-top: 0; }
.cranio-result { background: linear-gradient(135deg, #0F766E, #0B4F4A); color: #FFFFFF; border-radius: 16px; padding: 1.7rem 1.9rem; }
.cranio-result .count { font-size: 3.2rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.05; }
.cranio-result .split { display: flex; gap: 4px; height: 18px; margin: 1.3rem 0 .5rem; } .cranio-result .split i { border-radius: 9px; min-width: 4px; }
.cranio-result .ends { display: flex; justify-content: space-between; font-weight: 600; }
.cranio-result .facts { display: grid; gap: .6rem; margin-top: 1.3rem; }
.cranio-result .facts div { display: grid; grid-template-columns: 110px 1fr; gap: .9rem; align-items: center; background: #FFFFFF1F; border-radius: 12px; padding: .75rem 1rem; }
.cranio-result .facts b { font-size: 1.5rem; white-space: nowrap; }
.cranio-result.empty { display: grid; place-items: center; text-align: center; min-height: 24rem; } .cranio-result.empty b { display: block; font-size: 1.5rem; margin-bottom: .4rem; }
</style>"""


def render():
    model = results.final_model()
    if model is None:
        missing(27)
        return
    st.markdown(CSS, unsafe_allow_html=True)
    left, right = st.columns(2, gap="small")
    with left, st.container(border=True, key="cranio_inner_upload"):
        st.markdown("#### Upload a measurement file")
        file = st.file_uploader("Measurement file", type=["xls", "xlsx", "csv"], label_visibility="collapsed")
        items = "".join(f"<li><span><b>{LETTERS[i]}</b> {label}</span><small>{f"{AVERAGE} · " if name in SIDES else ""}{name.split()[0]} · mm</small></li>"
                        for i, (name, label) in enumerate(model.inputs.items()))
        st.markdown(f'<ul class="cranio-list">{items}</ul>', unsafe_allow_html=True)
        st.caption("One row for each case. The averages can also be given as right and left columns; the app averages them. "
                   "Other columns are ignored.")
        template = pd.DataFrame(columns=list(model.inputs))
        st.download_button("Download CSV template", template.to_csv(index=False),
                           file_name="cranioLab_measurements.csv", mime="text/csv")
        if file is not None:
            load(file, model)

    batch = st.session_state.get("batch")
    ready = batch is not None and st.session_state.get("cleaned_data") is not None
    with right:
        if ready and batch.missing_columns:
            st.error("The file has no column for: " + ", ".join(batch.missing_columns) + ". Use the CSV template's headings. For orbital width or height, right and left columns also work.")
        elif ready:
            show_result(batch)
        else:
            st.markdown('<div class="cranio-result empty"><div><b>No file yet</b>Upload a file to estimate many cases at once.</div></div>',
                        unsafe_allow_html=True)
    if ready:
        if not batch.missing_columns:
            show_cases(batch, st.session_state.dataset_key)
        with st.expander("File checks"):
            show_checks(st.session_state.cleaned_data)


def load(file, model):
    contents = file.getvalue()
    key = (file.name, sha256(contents).hexdigest())
    if key == st.session_state.get("dataset_key"):
        return
    try:
        table = read_upload(file.name, contents)
    except Exception as error:  # Excel readers raise their own error types for damaged files
        st.error(f"Could not read the file: {error}")
        return
    with st.spinner(f"Estimating {len(table):,} cases…"):
        st.session_state.batch = estimate_file(table, model)
    st.session_state.cleaned_data, st.session_state.dataset_key = table, key


def show_result(batch):
    """The summary card, drawn like the result card of the Estimate page."""
    table = batch.table
    female = int((table["Estimated sex"] == "Female").sum())
    male, flagged = len(table) - female, int((table["Outside training range"] != "").sum())
    facts = []
    facts.append((f"{flagged:,}", "outside the range seen in training" + (", less reliable" if flagged else "")))
    if batch.skipped:
        facts.append((f"{batch.skipped:,}", "skipped because a measurement is missing or not a positive number"))
    rows = "".join(f"<div><b>{value}</b><span>{text}</span></div>" for value, text in facts)
    split = (f'<div class="split"><i style="flex:{female};background:#F6C89F"></i><i style="flex:{male};background:#7FE0CC"></i></div>'
             f'<div class="ends"><span>Female {female:,}</span><span>Male {male:,}</span></div>') if len(table) else ""
    st.markdown(f'<div class="cranio-result"><div>Cases estimated</div><div class="count">{len(table):,}</div>{split}'
                f'<div class="facts">{rows}</div></div>', unsafe_allow_html=True)


def show_cases(batch, key):
    table = batch.table
    st.markdown("#### Every case")
    view = st.segmented_control("Show", ["All", "Female", "Male", "Outside training range"],
                                default="All", key="batch_view", label_visibility="collapsed") or "All"
    shown = table
    if view in ("Female", "Male"):
        shown = table[table["Estimated sex"] == view]
    elif view != "All":
        shown = table[table["Outside training range"] != ""]
    measurements = [c for c in table.columns if c not in ("Case", "Model output", "Estimated sex", "Outside training range")]
    st.dataframe(shown, hide_index=True, width="stretch", height=min(420, 38 + 35 * max(len(shown), 1)), column_config={
        **{m: st.column_config.NumberColumn(f"{m} (mm)", format="%.2f") for m in measurements},
        "Model output": st.column_config.NumberColumn("Model output", help="0 = female, 1 = male; 0.5 is the cut-off",
                                                      format="%.2f")})
    st.download_button("Download estimates (CSV)", table.to_csv(index=False), type="primary",
                       file_name=f"cranioLab_estimates_{key[0].rsplit('.', 1)[0]}.csv", mime="text/csv")


def show_checks(data):
    st.markdown("**Missing values per column**")
    st.dataframe(data.isna().sum().rename("Missing").rename_axis("Column").reset_index(), hide_index=True, width="stretch")
    st.metric("Duplicate rows", int(data.duplicated().sum()))
