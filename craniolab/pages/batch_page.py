"""Batch page: upload a measurement file, estimate every record with the final QCNN, and compare
with the recorded sex when the file has it."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from craniolab import results
from craniolab.batch import estimate_file
from craniolab.charts import count_bars
from craniolab.measurements import read_upload
from craniolab.style import missing, page_heading
from dataset import VERIFIED_WORKBOOKS

LETTERS = "ABCD"
# Kept with the page that uses them, so the page never shows without its styles.
CSS = """<style>
.cranio-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .75rem; margin: .3rem 0 1rem; }
.cranio-tile { background: #FFFFFF; border: 1.5px solid #D6E7E2; border-radius: 16px; padding: .8rem 1rem; }
.cranio-tile span { display: block; font-size: .9rem; font-weight: 600; color: #17433F; }
.cranio-tile b { display: block; font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em; color: #17433F; line-height: 1.2; }
.cranio-tile small { color: #4B6B66; font-size: .8rem; } .cranio-tile.main { border-color: #0F766E; background: #E8F5F1; }
.cranio-matrix { display: grid; grid-template-columns: 1fr 1fr; gap: .5rem; margin: .3rem 0 1rem; }
.cranio-matrix div { border-radius: 14px; padding: .7rem .9rem; } .cranio-matrix .hit { background: #0F766E; color: #FFFFFF; }
.cranio-matrix .miss { background: #F1F5F4; color: #17433F; } .cranio-matrix b { display: block; font-size: 1.5rem; font-weight: 800; }
.cranio-matrix small { font-size: .78rem; opacity: .85; }
</style>"""


def render():
    model = results.final_model()
    if model is None:
        missing(27)
        return
    st.markdown(CSS, unsafe_allow_html=True)
    page_heading("Estimate every record in a file", "BATCH ESTIMATE")
    upload, needs = st.columns([1.5, 1], gap="medium")
    with upload:
        with st.container(border=True, key="cranio_inner_upload"):
            st.markdown("#### Upload measurements")
            file = st.file_uploader("Measurement file", type=["xls", "xlsx", "csv"], label_visibility="collapsed")
            template = pd.DataFrame(columns=["Gender", "Ethnicity", *model.inputs])
            st.download_button("Download CSV template", template.to_csv(index=False),
                               file_name="cranioLab_measurements.csv", mime="text/csv")
    with needs:
        with st.container(border=True, key="cranio_inner_schema"):
            st.markdown("#### What the file needs")
            items = "".join(f"<li><span><b>{LETTERS[i]}</b> {label}</span><small>{name.split()[0]} · mm</small></li>"
                            for i, (name, label) in enumerate(model.inputs.items()))
            st.markdown(f'<ul class="cranio-list">{items}<li class="optional"><span>Gender and Ethnicity</span>'
                        '<small>optional</small></li></ul>', unsafe_allow_html=True)

    if file is not None:
        load(file, model)
    batch = st.session_state.get("batch")
    if batch is not None and st.session_state.get("cleaned_data") is not None:
        show_batch(batch, st.session_state.dataset_key)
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
    with st.spinner(f"Estimating {len(table):,} records…"):
        st.session_state.batch = estimate_file(table, model)
    st.session_state.cleaned_data, st.session_state.dataset_key = table, key


def tiles(items, main=None):
    cells = "".join(f'<div class="cranio-tile{" main" if label == main else ""}"><span>{label}</span><b>{value}</b>'
                    f'{f"<small>{note}</small>" if note else ""}</div>' for label, value, note in items)
    st.markdown(f'<div class="cranio-tiles">{cells}</div>', unsafe_allow_html=True)


def show_batch(batch, key):
    if batch.missing_columns:
        st.error("The file has no column for: " + ", ".join(batch.missing_columns) + ". Use the CSV template's headings. For orbital width or height, right and left columns also work.")
        return
    table = batch.table
    if key[1] in VERIFIED_WORKBOOKS:
        st.info("This is the project dataset. The QCNN was trained on these records, so agreement here is higher "
                "than on new skulls. The Comparison page gives the scores on unseen test folds.")

    female = int((table["Estimated sex"] == "Female").sum())
    flagged = int((table["Outside training range"] != "").sum())
    st.markdown("#### Estimates")
    tiles([("Records estimated", f"{len(table):,}", f"{batch.skipped} skipped (missing values)" if batch.skipped else ""),
           ("Estimated female", f"{female:,}", f"{female / max(len(table), 1):.0%}"),
           ("Estimated male", f"{len(table) - female:,}", f"{(len(table) - female) / max(len(table), 1):.0%}"),
           ("Outside training range", f"{flagged:,}", "less reliable" if flagged else "")])

    if batch.agreement:
        a = batch.agreement
        st.markdown(f"#### Agreement with the recorded sex · {a['Records']:,} records")
        scores, matrix = st.columns([1.6, 1], gap="medium")
        with scores:
            tiles([(name, f"{a[name]:.1%}", "main metric" if name == "Macro F1" else "")
                   for name in ("Macro F1", "Accuracy", "Female recall", "Male recall")], main="Macro F1")
        with matrix:
            c = batch.confusion
            cells = "".join(f'<div class="{"hit" if r == e else "miss"}"><b>{c.loc[r, e]:,}</b><small>recorded {r.lower()} → estimated {e.lower()}</small></div>'
                            for r in c.index for e in c.columns)
            st.markdown(f'<div class="cranio-matrix">{cells}</div>', unsafe_allow_html=True)

    st.markdown("#### Every record")
    view = st.segmented_control("Show", ["All", "Disagrees with recorded sex", "Outside training range"],
                                default="All", key="batch_view", label_visibility="collapsed") or "All"
    shown = table
    if view.startswith("Disagrees") and "Agrees" in table:
        shown = table[table["Agrees"] == "No"]
    elif view.startswith("Outside"):
        shown = table[table["Outside training range"] != ""]
    measurements = [c for c in table.columns if c not in ("Record", "Recorded sex", "Ethnicity", "Model output",
                                                          "Estimated sex", "Outside training range", "Agrees")]
    st.dataframe(shown, hide_index=True, width="stretch", height=420, column_config={
        **{m: st.column_config.NumberColumn(f"{m} (mm)", format="%.2f") for m in measurements},
        "Model output": st.column_config.NumberColumn("Model output", help="0 = female, 1 = male; 0.5 is the cut-off",
                                                      format="%.2f")})
    st.download_button("Download estimates (CSV)", table.to_csv(index=False), type="primary",
                       file_name=f"cranioLab_estimates_{key[0].rsplit('.', 1)[0]}.csv", mime="text/csv")


def show_checks(data):
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown("**Missing values per column**")
        st.dataframe(data.isna().sum().rename("Missing").rename_axis("Column").reset_index(), hide_index=True, width="stretch")
        st.metric("Duplicate rows", int(data.duplicated().sum()))
    with right:
        for column, title in (("Gender", "Sex"), ("Ethnicity", "Ethnicity")):
            if column in data.columns:
                st.markdown(f"**{title}**")
                st.altair_chart(count_bars(data[column].value_counts(), title), width="stretch")
