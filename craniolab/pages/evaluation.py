"""Evaluation page: how the QCNN was developed, and how it compares with the classical models."""

import math
from html import escape

import pandas as pd
import streamlit as st

from craniolab import results
from craniolab.charts import dot_range
from craniolab.style import missing, page_heading, question

MEASURES = {"Accuracy": "Accuracy", "Female correct": "Female recall",
            "Male correct": "Male recall", "Macro F1": "Macro F1"}


def render():
    page_heading("Model evaluation", "SAVED EXPERIMENTS")
    compared = results.comparison()
    show_work()
    if compared is None:
        missing(28)
        return
    show_comparison(compared)
    show_details(compared)


# ---------- How the QCNN was developed ----------

def show_work():
    steps = results.timeline()
    with st.container(border=True, key="cranio_inner_work"):
        if not steps:
            missing("01–28")
            return
        milestones = [s for s in steps if s.kind == "milestone" and s.score]
        notebooks = sorted({n for s in steps for n in s.notebooks})
        found = [results.decisions(folder) for folder in tuning_folders()]
        tested = sum(item["tested"] for item in found if item is not None)
        summary = f"{len(notebooks)} notebooks and {tested} tested settings"
        if len(milestones) >= 2:
            summary += f", from {milestones[0].score} ({milestones[0].name}) to {milestones[-1].score} ({milestones[-1].name})"
        question("How was the QCNN developed?", summary + ".")

        rows = []
        for step in steps:
            dot = "milestone" if step.kind == "milestone" else ("kept" if step.kept else "")
            span = f"{step.notebooks[0]:02d}" + (f"–{step.notebooks[-1]:02d}" if len(step.notebooks) > 1 else "")
            rows.append(f'<li><div class="cranio-dot {dot}"></div><div class="cranio-when">Notebook {span}</div>'
                        f'<div class="cranio-step"><b>{escape(step.name)}</b><span>{escape(step.detail)}</span></div>'
                        f'<div class="cranio-score">{step.score}</div></li>')
        st.markdown(f'<ul class="cranio-timeline">{"".join(rows)}</ul>', unsafe_allow_html=True)
        st.markdown('<div class="cranio-legend">Dark dot: milestone model, with its mean test accuracy. '
                    'Filled dot: at least one change passed the notebook\'s decision rule. '
                    'Hollow dot: everything tested, nothing passed.</div>', unsafe_allow_html=True)

        with st.expander("Every setting tested"):
            st.dataframe(all_decisions(), hide_index=True, width="stretch",
                         column_config={"Gain in macro F1": st.column_config.NumberColumn(format="%+.4f")})


def tuning_folders():
    plan = pd.read_csv(results.TIMELINE, dtype=str).fillna("")
    return [folder for row in plan.itertuples() if row.Kind == "tuning" for folder in row.Results.split(";") if folder]


def all_decisions():
    titles = results.notebook_titles()
    plan = pd.read_csv(results.TIMELINE, dtype=str).fillna("")
    frames = []
    for row in plan.itertuples():
        if row.Kind != "tuning":
            continue
        numbers = results.notebook_numbers(row.Notebooks)
        for number, folder in zip(numbers, [f for f in row.Results.split(";") if f]):
            found = results.decisions(folder)
            if found is None:
                continue
            rows = found["rows"]
            name = "Alternative" if "Alternative" in rows else "Option"
            gain = rows["Difference" if "Difference" in rows else "Difference from reference"]
            passed = rows["Passes rule"].astype(bool) if "Passes rule" in rows else rows["Decision"].str.startswith("Adopt")
            frames.append(pd.DataFrame({"Notebook": f"{number:02d} {titles.get(number, '')}",
                                        "Setting tested": rows[name].astype(str),
                                        "Gain in macro F1": gain, "Passed": passed}))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------- Comparison with the classical models ----------

def show_comparison(compared):
    with st.container(border=True, key="cranio_inner_compare"):
        groups = sorted(compared.groups["Ethnicity"].unique())
        left, right = st.columns(2)
        group = left.segmented_control("Group", ["All"] + groups, default="All", key="compare_group") or "All"
        measure = right.segmented_control("Show", list(MEASURES), default="Accuracy", key="compare_measure") or "Accuracy"
        column = MEASURES[measure]

        rows = comparison_rows(compared, group, column)
        question("How does it compare with classical models?", comparison_sentence(compared, rows, group, measure))
        st.altair_chart(dot_range(rows, highlight=compared.name(compared.final), domain=axis_range(rows)),
                        width="stretch")
        range_note = f"bar = range ({compared.settings['interval']}); " if rows["Low"].notna().all() else ""
        st.caption(f"Dot = mean over {compared.test_folds}; {range_note}right column = model size. "
                   "Ethnicity is not an input to any model; it is only used to group the results.")

        chosen = st.pills("Full results for", rows["Label"].tolist(), default=compared.name(compared.final),
                          key="compare_model")
        if chosen:
            model_card(compared, rows.set_index("Label").loc[chosen, "Model"], group)


def comparison_rows(compared, group, column):
    if group == "All":
        source = compared.models.reset_index()
    else:
        source = compared.groups[compared.groups["Ethnicity"] == group].merge(
            compared.models[["Parameters", "Parameter unit"]], left_on="Model", right_index=True)
    with_range = column == "Accuracy"
    rows = pd.DataFrame({
        "Model": source["Model"],
        "Label": source["Display name"],
        "Value": source[column],
        "Low": source["Accuracy low"] if with_range else math.nan,
        "High": source["Accuracy high"] if with_range else math.nan,
        "Note": [f"{int(p):,} {unit}" for p, unit in zip(source["Parameters"], source["Parameter unit"])],
    })
    return rows.sort_values("Value", ascending=False).reset_index(drop=True)


def axis_range(rows):
    values = pd.concat([rows["Value"], rows["Low"], rows["High"]]).dropna()
    return math.floor((values.min() - 0.01) * 20) / 20, math.ceil((values.max() + 0.01) * 20) / 20


def comparison_sentence(compared, rows, group, measure):
    final = rows[rows["Model"] == compared.final].iloc[0]
    classical = rows[rows["Model"].map(compared.models["Type"]) == "Classical"].iloc[0]
    where = "on all records" if group == "All" else f"on {group} records"
    text = (f"{measure} {where}: <b>{escape(final.Label)} {final.Value:.1%}</b> with {final.Note}. "
            f"Best classical model: {escape(classical.Label)} {classical.Value:.1%} with {classical.Note}.")
    if group != "All":
        p_value = compared.tests.loc[compared.final, "p value"]
        verdict = "no significant difference" if p_value >= 0.05 else "a significant difference"
        text += f" Between ethnic groups the {escape(final.Label)} shows {verdict} (p = {p_value:.2f})."
    return text


def model_card(compared, model, group):
    info = compared.models.loc[model]
    scores = info if group == "All" else compared.groups[
        (compared.groups["Model"] == model) & (compared.groups["Ethnicity"] == group)].iloc[0]
    cards = st.columns(3) + st.columns(3)
    cards[0].metric("Type", info["Type"])
    cards[1].metric(info["Parameter unit"].capitalize(), f"{int(info['Parameters']):,}")
    for card, (label, column) in zip(cards[2:], MEASURES.items()):
        card.metric(label, f"{scores[column]:.1%}")
    if group != "All":
        st.caption(f"{group}: {int(scores['Records'])} records "
                   f"({int(scores['Female records'])} female, {int(scores['Male records'])} male).")


# ---------- Details ----------

def show_details(compared):
    with st.expander("More details"):
        st.markdown("**All metrics, mean over the test folds**")
        columns = ["Display name", "Type", "Parameters", "Accuracy", "Accuracy std", "Macro F1",
                   "Female recall", "Male recall", "ROC AUC"]
        percent = {c: st.column_config.NumberColumn(format="percent")
                   for c in ("Accuracy", "Accuracy std", "Macro F1", "Female recall", "Male recall")}
        st.dataframe(compared.models[columns].set_index("Display name"), width="stretch",
                     column_config=percent | {"ROC AUC": st.column_config.NumberColumn(format="%.3f")})

        st.markdown("**Accuracy by ethnicity**")
        by_group = compared.groups.pivot(index="Display name", columns="Ethnicity", values="Accuracy")
        by_group = by_group.loc[compared.models["Display name"]]
        by_group["p value"] = [compared.tests.loc[model, "p value"] for model in compared.models.index]
        st.dataframe(by_group, width="stretch", column_config={
            **{g: st.column_config.NumberColumn(format="percent") for g in by_group.columns[:-1]},
            "p value": st.column_config.NumberColumn(format="%.2f")})

        unseen = results.unseen_ethnicity()
        if unseen is not None:
            st.markdown(f"**{compared.name(compared.final)} on an ethnicity it never saw in training**")
            shown = unseen[["Ethnicity", "Training records", "Test records", "Seen accuracy", "Unseen accuracy", "Change"]]
            st.dataframe(shown, hide_index=True, width="stretch", column_config={
                "Seen accuracy": st.column_config.NumberColumn("Included in training", format="percent"),
                "Unseen accuracy": st.column_config.NumberColumn("Left out of training", format="percent"),
                "Change": st.column_config.NumberColumn(format="percent")})

        s = compared.settings
        st.markdown(
            f"- **Test folds:** {compared.test_folds}, fold seeds {', '.join(map(str, s['fold_seeds']))}; "
            f"{s['records']:,} records, each tested once per repeat.\n"
            f"- **Threshold:** {s['threshold']} for every model.\n"
            f"- **95% range:** {s['interval']}.\n"
            f"- **Ethnicity test:** {s['group_test']}.\n"
            f"- **Sources:** QCNN predictions from {s['qcnn_predictions_from']}; classical settings from "
            f"{s['classical_settings_from']}.")
