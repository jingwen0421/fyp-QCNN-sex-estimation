"""Dataset page: upload a measurement file and check it."""

from hashlib import sha256
from html import escape

import pandas as pd
import streamlit as st

from craniolab.charts import count_bars
from craniolab.measurements import LABELS, column_lookup, find_column, read_upload
from craniolab.style import page_heading

SHORT = ["Overall width", "Right width", "Left width", "Overall height", "Right height", "Left height", "Width", "Height"]


def render():
    page_heading("Measurement dataset", "DATASET")
    upload, schema = st.columns([1.65, 1], gap="medium")
    with upload:
        with st.container(border=True, key="cranio_inner_upload"):
            st.markdown("### Upload dataset")
            file = st.file_uploader("Measurement file", type=["xls", "xlsx", "csv"], label_visibility="collapsed")
            st.download_button("Download CSV template", pd.DataFrame(columns=list(LABELS)).to_csv(index=False),
                               file_name="cranioLab_measurements.csv", mime="text/csv")
    with schema:
        with st.container(border=True, key="cranio_inner_schema"):
            st.markdown("### Required measurements")
            items = "".join(f"<li>{label}</li>" for label in LABELS.values())
            st.markdown(f'<ul class="cranio-list">{items}</ul>', unsafe_allow_html=True)

    if file is not None:
        load(file)
    data = st.session_state.get("cleaned_data")
    if data is not None:
        show_dataset(data, (st.session_state.get("dataset_key") or ("Dataset",))[0])


def load(file):
    key = (file.name, sha256(file.getvalue()).hexdigest())
    if key == st.session_state.get("dataset_key"):
        return
    try:
        st.session_state.cleaned_data = read_upload(file.name, file.getvalue())
    except Exception as error:  # Excel readers raise their own error types for damaged files
        st.error(f"Could not load the file: {error}")
        return
    st.session_state.dataset_key = key
    st.session_state.prediction = None  # an earlier estimate belongs to the earlier file


def show_dataset(data, filename):
    st.caption(f"Active dataset: {filename}")
    totals = st.columns(3)
    totals[0].metric("Records", len(data))
    totals[1].metric("Columns", len(data.columns))
    totals[2].metric("File type", filename.split(".")[-1].upper())

    preview, checks, distributions, summary = st.tabs(["Preview", "Input checks", "Distributions", "Summary"])
    with preview:
        show_preview(data)
    with checks:
        show_checks(data)
    with distributions:
        show_distributions(data)
    with summary:
        numbers = data.select_dtypes(include="number")
        if numbers.empty:
            st.info("No numeric columns found.")
        else:
            st.dataframe(numbers.describe(), width="stretch")


def show_preview(data):
    rows = data.head(10)
    st.caption(f"First {len(rows)} of {len(data):,} records")
    lookup = column_lookup(data)
    body = []
    for position, (_, record) in enumerate(rows.iterrows(), start=1):
        cells = [record.get("No.", position), record.get("Gender", "—")]
        for name in LABELS:
            column = lookup.get(" ".join(name.split()).casefold())
            number = pd.to_numeric(record[column], errors="coerce") if column is not None else None
            cells.append(f"{number:.2f}" if number is not None and pd.notna(number) else "—")
        body.append("<tr>" + "".join(f"<td>{escape(str(cell))}</td>" for cell in cells) + "</tr>")
    orbital = sum("orbital" in label.lower() for label in LABELS.values())
    header = "".join(f'<th scope="col">{label}</th>' for label in SHORT)
    st.markdown(
        '<div class="cranio-table-wrap"><table class="cranio-table" aria-label="Measurement preview"><thead><tr>'
        '<th rowspan="2" scope="col">Record</th><th rowspan="2" scope="col">Reference sex</th>'
        f'<th colspan="{orbital}" scope="colgroup">Orbital measurements</th>'
        f'<th colspan="{len(LABELS) - orbital}" scope="colgroup">Nasal measurements</th>'
        f'</tr><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>', unsafe_allow_html=True)
    with st.expander("All columns"):
        st.dataframe(rows, hide_index=True, width="stretch")


def show_checks(data):
    checks = []
    for name, label in LABELS.items():
        column = find_column(data, name)
        bad = None if column is None else int(pd.to_numeric(data[column], errors="coerce").isna().sum())
        checks.append({"Measurement": label, "Column present": column is not None, "Missing or not a number": bad})
    st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
    left, right = st.columns(2)
    with left:
        st.markdown("#### Missing values")
        st.dataframe(data.isna().sum().rename("Missing").rename_axis("Column").reset_index(), hide_index=True, width="stretch")
    with right:
        st.markdown("#### Duplicate rows")
        st.metric("Duplicate rows", int(data.duplicated().sum()))


def show_distributions(data):
    for column, title in (("Gender", "Sex"), ("Ethnicity", "Ethnicity")):
        if column in data.columns:
            st.markdown(f"#### {title}")
            st.altair_chart(count_bars(data[column].value_counts(), title), width="stretch")
    if {"Gender", "Ethnicity"} <= set(data.columns):
        st.markdown("#### Sex by ethnicity")
        st.dataframe(pd.crosstab(data["Ethnicity"], data["Gender"], margins=True, margins_name="Total"), width="stretch")
