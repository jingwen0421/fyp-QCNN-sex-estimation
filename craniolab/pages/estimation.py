"""Sex estimation page: enter four measurements (or pick an uploaded record) and run the final QCNN."""

from html import escape

import pandas as pd
import streamlit as st

from craniolab import results
from craniolab.charts import SKULL, influence_bars, lean_bar
from craniolab.measurements import find_column
from craniolab.style import missing, page_heading

LETTERS = "ABCD"  # the labels drawn on the skull, in the model's input order
SOURCES = ["Enter measurements", "Pick from uploaded data"]


def render():
    page_heading("Sex estimation", "SAMPLE WORKSPACE")
    model, ranges, compared = results.final_model(), results.input_summary(), results.comparison()
    if model is None or ranges is None:
        missing(27)
        return

    # Picking an uploaded record is offered only once a file has been uploaded on the Dataset page.
    uploaded = st.session_state.get("cleaned_data") is not None
    source = (st.segmented_control("Input", SOURCES, default=SOURCES[0], key="estimate_source") or SOURCES[0]) \
        if uploaded else SOURCES[0]
    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        with st.container(border=True, key="cranio_inner_sample"):
            request = enter_measurements(model, ranges, compared) if source == SOURCES[0] \
                else pick_record(model, compared)
    if request:
        try:
            st.session_state.prediction = {**request, "result": model.predict(request["values"])}
        except ValueError as error:
            st.session_state.prediction = None
            left.error(str(error))
    with right:
        with st.container(border=True, key="cranio_inner_result"):
            show_result(model, compared, source)


def enter_measurements(model, ranges, compared):
    st.markdown("### Measurements")
    st.markdown(SKULL, unsafe_allow_html=True)
    st.caption(f"The final QCNN uses these {len(model.inputs)} measurements, in millimetres.")

    example = st.columns(2)
    for column, sex in zip(example, ("Female", "Male")):
        column.button(f"Example: average {sex.lower()}", key=f"example_{sex}", width="stretch",
                      on_click=fill_example, args=(ranges, model, sex))

    with st.form("measurements"):
        values = {}
        grid = st.columns(2)
        for i, (name, label) in enumerate(model.inputs.items()):
            usual = ranges.loc[name]
            st.session_state.setdefault(f"input_{i}", None)
            values[name] = grid[i % 2].number_input(
                f"{LETTERS[i]} · {label}", key=f"input_{i}", min_value=0.0, step=0.01,
                format="%.2f", placeholder="mm",
                help=f"Usual range {usual['Usual low']:.1f}–{usual['Usual high']:.1f} mm (middle 90% of the records)")
        groups = sorted(compared.groups["Ethnicity"].unique()) if compared is not None else []
        ethnicity = st.selectbox("Recorded ethnicity (optional)", groups, index=None, placeholder="Not recorded",
                                 help="Not used by the model. It only chooses which test results are shown with the estimate.")
        submitted = st.form_submit_button("Estimate sex", type="primary", width="stretch")

    if not submitted:
        return None
    if any(value is None for value in values.values()):
        st.error("Enter all four measurements first.")
        return None
    return {"source": SOURCES[0], "values": values, "ethnicity": ethnicity, "recorded": None}


def fill_example(ranges, model, sex):
    for i, name in enumerate(model.inputs):
        st.session_state[f"input_{i}"] = round(float(ranges.loc[name, f"{sex} average"]), 2)


def pick_record(model, compared):
    st.markdown("### Uploaded record")
    data = st.session_state.get("cleaned_data")
    columns = {name: find_column(data, name) for name in model.inputs}
    absent = [model.inputs[name] for name, column in columns.items() if column is None]
    if absent:
        st.error(f"The uploaded file has no column for: {', '.join(absent)}.")
        return None

    position = st.selectbox("Record", range(len(data)), index=None, placeholder="Choose a row",
                            format_func=lambda row: f"Row {row + 1}")
    if position is None:
        return None
    record = data.iloc[position]
    values = {name: pd.to_numeric(record[column], errors="coerce") for name, column in columns.items()}
    st.dataframe(pd.DataFrame({"Measurement": [f"{LETTERS[i]} · {label}" for i, label in enumerate(model.inputs.values())],
                               "mm": [values[name] for name in model.inputs]}),
                 hide_index=True, width="stretch", column_config={"mm": st.column_config.NumberColumn(format="%.2f")})

    ethnicity = recorded_text(data, record, "Ethnicity")
    groups = set(compared.groups["Ethnicity"]) if compared is not None else set()
    sex = recorded_text(data, record, "Gender")
    if not st.button("Estimate sex", type="primary", width="stretch"):
        return None
    if any(pd.isna(value) for value in values.values()):
        st.error("This record is missing one of the four measurements.")
        return None
    return {"source": SOURCES[1], "values": values, "ethnicity": ethnicity.title() if ethnicity and ethnicity.title() in groups else None,
            "recorded": {"F": "Female", "M": "Male"}.get((sex or "").upper())}


def recorded_text(data, record, name):
    column = find_column(data, name)
    return str(record[column]).strip() if column is not None and pd.notna(record[column]) else None


def show_result(model, compared, source):
    st.markdown("### Result")
    st.caption(f"Final QCNN · {model.settings['parameters']} parameters · simulated quantum circuit")
    prediction = st.session_state.get("prediction")
    if not isinstance(prediction, dict) or prediction.get("source") != source or "result" not in prediction:
        st.write("No estimate yet.")
        return

    result = prediction["result"]
    st.markdown(f'<div class="cranio-output {result.label.lower()}">{result.label}</div>', unsafe_allow_html=True)
    distance = abs(result.probability_male - model.threshold)
    strength = "close to the cut-off" if distance < 0.1 else "a clear lean"
    st.caption(f"Model output {result.probability_male:.2f} (0 = female, 1 = male, cut-off {model.threshold}): {strength}.")
    st.markdown(lean_bar(result.probability_male), unsafe_allow_html=True)

    if prediction.get("recorded"):
        match = "matches" if prediction["recorded"] == result.label else "does not match"
        st.markdown(f'<div class="cranio-note">Recorded sex: <b>{prediction["recorded"]}</b>. The estimate {match}.</div>',
                    unsafe_allow_html=True)
    if result.outside_range:
        names = ", ".join(model.inputs[name] for name in result.outside_range)
        st.warning(f"Outside the range seen in training: {names}. Check the value.")

    st.markdown("**What pushed the decision**")
    labels = {name: f"{LETTERS[i]} · {label}" for i, (name, label) in enumerate(model.inputs.items())}
    st.markdown(influence_bars(result.influence, labels), unsafe_allow_html=True)
    st.caption("Change in the model output when that measurement is replaced by the average of all records.")

    if compared is not None:
        st.markdown(reliability(compared, prediction.get("ethnicity")), unsafe_allow_html=True)


def reliability(compared, ethnicity):
    """How often the final QCNN was right on the test folds, for this group (or all records)."""
    if ethnicity:
        row = compared.groups[(compared.groups["Model"] == compared.final) & (compared.groups["Ethnicity"] == ethnicity)].iloc[0]
        who, records = f"{ethnicity} skulls", int(row["Records"])
    else:
        row, who, records = compared.models.loc[compared.final], "all skulls", compared.settings["records"]
    text = (f"<b>How reliable is this?</b> On the test folds, for {escape(who)} ({records:,}), the QCNN was right "
            f"<b>{row['Accuracy']:.1%}</b> of the time: {row['Male recall']:.0%} of males and {row['Female recall']:.0%} of females.")
    if row["Female recall"] < row["Male recall"]:
        text += " Female skulls are identified less often than male skulls."
    return f'<div class="cranio-note">{text}</div>'
