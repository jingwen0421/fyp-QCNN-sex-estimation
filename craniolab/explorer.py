"""The Estimate page, and the Model and Comparison pages that the app no longer links to (app.py).

They are one HTML page (explorer.html) that runs the final QCNN in the browser, so every chart
updates as soon as a value changes. This module collects what that page shows from the saved
results; nothing here is a typed-in result. It never reads the patient workbook, so the app can run
online: notebook 31 saved the counts and group scores the pages need, with no single record. On load the page checks that its
QCNN gives the same output as the saved PennyLane model and says so if it does not."""

import json
from base64 import b64encode
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from craniolab import results
from craniolab.batch import input_values
from craniolab.style import TEAL, missing

TEMPLATE = Path(__file__).resolve().parent / "explorer.html"
METRICS = ["Macro F1", "Accuracy", "ROC AUC", "Female recall", "Male recall"]
LETTERS = "ABCD"
EXPERIMENTS = {  # tuning notebooks, in the order they ran, and the column naming each setting tried
    "qcnn_input_selection": ("Inputs", "Alternative"), "qcnn_training_settings": ("Training", "Alternative"),
    "qcnn_circuit_settings": ("Circuit", "Alternative"), "qcnn_class_weighting": ("Class weights", "Alternative"),
    "qcnn_combined_settings": ("Combined", "Alternative"), "qcnn_ethnicity_inputs": ("Ethnicity input", "Option"),
    "qcnn_reuploading": ("Re-uploading", "Option"),
}
FAIR = results.FAIR  # notebook 30: the models compared on the Comparison page
FILES = [f"{FAIR}/app_summary.csv", f"{FAIR}/app_model_info.csv", f"{FAIR}/app_test_predictions.csv",
         f"{FAIR}/app_group_metrics.csv", f"{FAIR}/app_group_tests.csv", "final_comparison/summary.csv",
         "final_qcnn/weights.npy", "final_qcnn/settings.json", "final_qcnn/input_summary.csv",
         "baseline_cross_validation/summary.csv", "final_qcnn_training/loss_history.csv",
         "ethnicity_analysis/unseen_ethnicity.csv", "ethnicity_analysis/ethnicity_as_input.csv",
         "app_summaries/group_scores.csv", "app_summaries/skull_grid.csv", "app_summaries/settings.json",
         *[f"{folder}/decisions.csv" for folder in EXPERIMENTS]]

# Gray's Anatomy (1918), Fig. 190 "The skull from the front", H. V. Carter. Public domain,
# downloaded from Wikimedia Commons (File:Gray190.png) and kept here so the app works offline.
SKULL_IMAGE = Path(__file__).resolve().parent / "Gray190.png"
# Ends of each line, on the landmarks named in the dataset: A lateral orbital margin (Ec) to dacryon (Dc), B upper to
# lower orbital margin (UMo-Lmo), C widest part of the nasal opening (RAI-LAI), D rhinion, the lower tip of the nasal
# bones (Rh), to nasospinale, the bottom midpoint of the opening (Ns). D does not start at the nasion higher up.
SKULL_LINES = {"A": (77, 285, 170, 285), "B": (128, 246, 128, 338), "C": (170, 385, 241, 385), "D": (208, 312, 208, 413)}
SKULL_BADGES = {"A": (40, 285), "B": (128, 226), "C": (270, 385), "D": (270, 330)}


def scores(actual, probability):
    actual, estimate = actual.astype(int), (probability >= .5).astype(int)
    return {"Accuracy": accuracy_score(actual, estimate), "Macro F1": f1_score(actual, estimate, average="macro"),
            "Female recall": recall_score(actual, estimate, pos_label=0),
            "Male recall": recall_score(actual, estimate, pos_label=1), "ROC AUC": roc_auc_score(actual, probability)}


def skull():
    marks = ""
    for k, (x1, y1, x2, y2) in SKULL_LINES.items():
        ends = f"M{x1} {y1 - 8}V{y1 + 8}M{x2} {y2 - 8}V{y2 + 8}" if y1 == y2 else f"M{x1 - 8} {y1}H{x1 + 8}M{x2 - 8} {y2}H{x2 + 8}"
        bx, by = SKULL_BADGES[k]
        end = (x1, y1) if k == "A" else (x2, y2) if k == "C" else ((x1 + x2) / 2, (y1 + y2) / 2)
        marks += (f'<g class="dim" data-m="{k}"><path class="halo" d="M{x1} {y1}L{x2} {y2}{ends}"/><path d="M{x1} {y1}L{x2} {y2}{ends}"/></g>'
                  f'<line class="lead" data-m="{k}" x1="{bx}" y1="{by}" x2="{end[0]}" y2="{end[1]}"/>'
                  f'<g class="bdg" data-m="{k}"><circle cx="{bx}" cy="{by}" r="15"/><text x="{bx}" y="{by + 6}">{k}</text></g>')
    return f"""<svg viewBox="0 20 420 560" role="img" aria-label="Front of the skull with measurements A to D">
<style>.dim path{{fill:none;stroke:{TEAL};stroke-width:4;stroke-linecap:round}} .dim .halo{{stroke:white;stroke-width:9;opacity:.9}}
.dim.on path:not(.halo){{stroke:#F59E0B;stroke-width:6}} .bdg circle{{fill:{TEAL};stroke:white;stroke-width:3}} .bdg.on circle{{fill:#F59E0B}}
.bdg text{{fill:white;font:700 16px sans-serif;text-anchor:middle}} .lead{{stroke:{TEAL};stroke-width:1.5;stroke-dasharray:3 3}}</style>
<defs><clipPath id="crop"><rect x="0" y="20" width="408" height="560"/></clipPath></defs>
<image href="data:image/png;base64,{b64encode(SKULL_IMAGE.read_bytes()).decode()}" width="582" height="600" clip-path="url(#crop)" style="filter:grayscale(1) contrast(1.1)" opacity=".85"/>{marks}</svg>"""


@st.cache_data(show_spinner="Preparing the results…")
def _payload(stamps):
    model = results.final_model()
    info = results.table(FAIR, "app_model_info.csv", index_col="Model")
    summary = results.table(FAIR, "app_summary.csv", index_col="Model")
    earlier = results.table("final_comparison", "summary.csv", index_col="Model")  # notebook 28, for the QCNN stages
    ranges = results.input_summary()
    predictions = results.table(FAIR, "app_test_predictions.csv")
    settings = model.settings
    inputs = list(model.inputs)
    final = info.index[info["Final model"]][0]
    shown = [m for m in summary.index if info.loc[m, "Type"] == "Classical" or m == final]
    predictions = predictions[predictions.Model.isin(shown)]

    group_scores = results.table("app_summaries", "group_scores.csv")  # notebook 31
    grid = results.table("app_summaries", "skull_grid.csv")
    grid_settings = json.loads((results.RESULTS / "app_summaries" / "settings.json").read_text())

    models = []
    for name in sorted(shown, key=lambda m: -summary.loc[m, "Macro F1"]):
        rows = predictions[predictions.Model == name]
        folds = [scores(f.actual_label, f.probability_male) for _, f in rows.groupby(["Repeat", "Fold"])]
        by_group = {g.Ethnicity: {k: float(g[k]) for k in METRICS}
                    for _, g in group_scores[group_scores.Model == name].iterrows()}
        models.append({
            "name": "QCNN" if name == final else info.loc[name, "Display name"], "final": bool(name == final),
            "params": int(info.loc[name, "Parameters"]), "unit": info.loc[name, "Parameter unit"],
            "mean": {k: float(summary.loc[name, k]) for k in METRICS},
            "std": {k: float(summary.loc[name, k + " std"]) for k in METRICS},
            "folds": {k: [round(f[k], 4) for f in folds] for k in METRICS}, "eth": by_group,
        })

    # How often test skulls with a similar output were really male (10 bins of the model output)
    tested = predictions[predictions.Model == final]
    bins = pd.cut(tested.probability_male, np.linspace(0, 1, 11), include_lowest=True, labels=False)
    calib = tested.groupby(bins).actual_label.agg(["mean", "size"]).reindex(range(10)).fillna(0)

    early = results.table("baseline_cross_validation", "summary.csv", index_col=0, header=[0, 1])
    stages = [{"name": "Initial QCNN", "nb": "notebook 04", "Macro F1": float(early.loc["Initial QCNN", ("Macro F1", "mean")]),
               "Accuracy": float(early.loc["Initial QCNN", ("Accuracy", "mean")])}]
    for name, label, notebooks in (("Improved QCNN", "Improved QCNN", "notebook 15"), (final, "Tuned QCNN", "notebooks 16–23")):
        stages.append({"name": label, "nb": notebooks, "Macro F1": float(earlier.loc[name, "Macro F1"]),
                       "Accuracy": float(earlier.loc[name, "Accuracy"])})

    tuning = []
    for folder, (group, column) in EXPERIMENTS.items():
        for _, row in results.table(folder, "decisions.csv").iterrows():
            tuning.append({"group": group, "change": str(row[column]), "diff": float(row["Difference"]),
                           "kept": bool(row["Passes rule"])})

    # Does ethnicity affect the final QCNN? Notebooks 26 and 30.
    groups = results.table(FAIR, "app_group_metrics.csv")
    groups = groups[groups.Model == final]
    tests = results.table(FAIR, "app_group_tests.csv", index_col="Model")
    unseen = results.table("ethnicity_analysis", "unseen_ethnicity.csv", index_col="Ethnicity")
    as_input = results.table("ethnicity_analysis", "ethnicity_as_input.csv", index_col="Model")
    with_ethnicity = as_input[as_input["Uses ethnicity"] & as_input.index.str.contains("QCNN")]
    ethnicity = {
        "groups": [{"name": r.Ethnicity, "records": int(r.Records), "female": int(r["Female records"]),
                    "male": int(r["Male records"]), "acc": float(r.Accuracy), "low": float(r["Accuracy low"]),
                    "high": float(r["Accuracy high"]), "frec": float(r["Female recall"]), "mrec": float(r["Male recall"]),
                    "unseen": float(unseen.loc[r.Ethnicity, "Unseen accuracy"])} for _, r in groups.iterrows()],
        "p": float(tests.loc[final, "p value"]),
        "without": float(as_input.loc[final, "Macro F1"]),
        "with": float(with_ethnicity["Macro F1"].iloc[0]), "with_name": with_ethnicity.index[0],
    }

    history = results.table("final_qcnn_training", "loss_history.csv")  # notebook 29, the final QCNN
    history = history[history.Repeat == 0]  # one line per fold of the first repeat
    config = settings["config"]
    # A few made-up skulls across the training range whose saved-model output the page must reproduce exactly
    low, high = (np.array([settings["training_range"][n][i] for n in inputs]) for i in (0, 1))
    check_rows = np.array([low, high, low + (high - low) * .25, low + (high - low) * .75,
                           [ranges.loc[n, "Female average"] for n in inputs], [ranges.loc[n, "Male average"] for n in inputs]])
    check = model.probability(model.scaler.transform(check_rows))

    return {
        "names": [model.inputs[n] for n in inputs], "codes": [n.split()[0] for n in inputs],
        "weights": np.asarray(model.weights, float).tolist(),
        "mean": model.scaler.mean_.tolist(), "scale": model.scaler.scale_.tolist(),
        "range": [settings["training_range"][n] for n in inputs],
        "sideLimit": [grid_settings["side_difference_mm"].get(n) for n in inputs],
        "female": [round(float(ranges.loc[n, "Female average"]), 2) for n in inputs],
        "male": [round(float(ranges.loc[n, "Male average"]), 2) for n in inputs],
        "start": [round(float(ranges.loc[n, "Male average"]), 2) for n in inputs],  # first values shown
        "grid": {"x": inputs.index(grid_settings["x_axis"]), "y": inputs.index(grid_settings["y_axis"]),
                 "bin": grid_settings["bin_mm"], "records": grid_settings["records"],
                 "cells": grid[["Nasal height from", "Orbital width from", "Female", "Male"]].values.tolist()},
        "calib": [[float(r["mean"]), int(r["size"])] for _, r in calib.iterrows()],
        "metrics": METRICS, "models": models, "ethnicity": ethnicity, "stages": stages, "tuning": tuning,
        "history": [{"fold": int(f), "loss": t["Validation loss"].round(4).tolist()} for f, t in history.groupby("Fold")],
        "train": {"lr": config["learning_rate"], "batch": config["batch_size"], "epochs": config["max_epochs"],
                  "patience": config["patience"], "best": settings["best_epoch"], "fit": settings["fitting_records"],
                  "stop": settings["stopping_records"], "params": settings["parameters"]},
        "check": [{"values": row.tolist(), "p": float(p)} for row, p in zip(check_rows, check)],
    }


def payload():
    """Everything the page shows, or None if a result file is missing."""
    paths = [results.RESULTS / f for f in FILES]
    if not all(p.is_file() for p in paths):
        return None
    return _payload(tuple(p.stat().st_mtime for p in paths))


def uploaded_records(table, inputs):
    """Cases of the uploaded file that have all four measurements, for the "load a case" list."""
    if table is None:
        return []
    columns = [input_values(table, name) for name in inputs]  # the same rules as the Batch page
    if any(numbers is None for numbers, _ in columns):
        return []
    values = pd.concat([numbers for numbers, _ in columns], axis=1)
    # The right and left values an average was worked out from; null where the file gave the average itself.
    sides = [pair.round(2).astype(object).where(pair.notna(), None).values.tolist() for _, pair in columns]
    records = []
    for position, (_, row) in enumerate(values.iterrows(), start=1):
        if row.notna().all() and (row > 0).all():
            records.append({"label": f"Case {position}", "values": [round(float(x), 2) for x in row],
                            "sides": [pair[position - 1] for pair in sides]})
    return records


def render(page):
    """page: "p1" Estimate, "p2" Model or "p3" Comparison."""
    data = payload()
    if data is None:
        missing("27, 28 and 30")
        return
    model = results.final_model()
    page_data = {**data, "records": uploaded_records(st.session_state.get("cleaned_data"), list(model.inputs))}
    html = (TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(page_data)).replace("__SKULL__", skull())
            .replace("__PAT__", str(data["train"]["patience"])).replace("__PAGE__", page))
    # Only our own template and saved numbers go in; upload values are numbers and the labels are built here.
    st.iframe(html, height="content")
