"""Everything the app shows about the experiments is read here, from the files the notebooks saved.

Nothing in this module contains a result. If a file is missing, the function returns None and the
page says which notebook to run."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import nbformat
import pandas as pd
import streamlit as st

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
NOTEBOOKS = PROJECT / "notebooks"
TIMELINE = Path(__file__).resolve().parent / "timeline.csv"


def _stamp(path):
    """Modification time, so cached reads refresh when a notebook rewrites the file."""
    return path.stat().st_mtime if path.is_file() else None


@st.cache_data(show_spinner=False)
def _read_csv(path, stamp, index_col=None, header=0):
    return pd.read_csv(path, index_col=index_col, header=header)


def table(folder, name, index_col=None, header=0):
    path = RESULTS / folder / name
    return _read_csv(path, _stamp(path), index_col, header) if path.is_file() else None


def mean_accuracy(folder, model):
    """Mean test accuracy of one model from a notebook's summary.csv (one or two header rows)."""
    path = RESULTS / folder / "summary.csv"
    if not path.is_file():
        return None
    two_rows = path.read_text(encoding="utf-8").splitlines()[1].split(",")[1:2] == ["mean"]
    summary = table(folder, "summary.csv", index_col=0, header=[0, 1] if two_rows else 0)
    if model not in summary.index:
        return None
    return float(summary.loc[model, ("Accuracy", "mean") if two_rows else "Accuracy"])


def settings(folder, name="settings.json"):
    path = RESULTS / folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------- Final comparison (notebook 30: every model with the same 4 inputs, all tuned) ----------

FAIR = "fair_comparison_original"

@dataclass
class Comparison:
    models: pd.DataFrame      # one row per model: display name, type, size and mean scores
    groups: pd.DataFrame      # one row per model and ethnicity
    tests: pd.DataFrame       # chi-square test per model
    settings: dict
    final: str                # name of the final QCNN in these files

    def name(self, model):
        return self.models.loc[model, "Display name"]

    @property
    def test_folds(self):
        s = self.settings
        return f"{s['repeats'] * s['folds']} test folds ({s['folds']}-fold cross-validation, repeated {s['repeats']} times)"


def comparison():
    summary = table(FAIR, "app_summary.csv", index_col="Model")
    info = table(FAIR, "app_model_info.csv", index_col="Model")
    groups = table(FAIR, "app_group_metrics.csv")
    tests = table(FAIR, "app_group_tests.csv", index_col="Model")
    if any(item is None for item in (summary, info, groups, tests)):
        return None
    # Show the final QCNN against the classical models; earlier QCNN versions stay in the files
    # and appear only on the timeline.
    shown = info[(info["Type"] == "Classical") | info["Final model"]]
    models = shown.join(summary).sort_values("Accuracy", ascending=False)
    groups = groups.merge(shown[["Display name"]], left_on="Model", right_index=True)
    final = shown.index[shown["Final model"]][0]
    return Comparison(models, groups, tests.loc[models.index], settings(FAIR), final)


def unseen_ethnicity():
    return table("ethnicity_analysis", "unseen_ethnicity.csv")


# ---------- Final model (notebook 27) ----------

@st.cache_resource(show_spinner="Loading the QCNN…")
def _load_model(stamp):
    from craniolab.model import FinalQCNN
    return FinalQCNN()


def final_model():
    path = RESULTS / "final_qcnn" / "weights.npy"
    return _load_model(_stamp(path)) if path.is_file() else None


def input_summary():
    return table("final_qcnn", "input_summary.csv", index_col="Measurement")


# ---------- Timeline of the project, built from the notebooks ----------

@st.cache_data(show_spinner=False)
def _notebook_titles(stamps):
    """The "## " title of every numbered notebook, by number."""
    titles = {}
    for path in sorted(NOTEBOOKS.glob("[0-9][0-9]_*.ipynb")):
        for cell in nbformat.read(path, as_version=4).cells:
            heading = re.search(r"^## (.+)$", cell.source, re.M) if cell.cell_type == "markdown" else None
            if heading:
                titles[int(path.name[:2])] = heading.group(1).strip()
                break
    return titles


def notebook_titles():
    stamps = tuple(_stamp(p) for p in sorted(NOTEBOOKS.glob("[0-9][0-9]_*.ipynb")))
    return _notebook_titles(stamps)


def notebook_numbers(span):
    """"05-09" -> [5, 6, 7, 8, 9]."""
    first, _, last = str(span).zfill(2).partition("-")
    return list(range(int(first), int(last or first) + 1))


def decisions(folder):
    """What one tuning notebook tested and which alternatives passed its decision rule."""
    rows = table(folder, "decisions.csv")
    if rows is None:
        return None
    name = "Alternative" if "Alternative" in rows else "Option"
    passed = rows["Passes rule"].astype(bool) if "Passes rule" in rows else rows["Decision"].str.startswith("Adopt")
    labels = rows[name].astype(str)
    if "Experiment" in rows:  # notebook 16 lists bare values such as "1"; name them after the experiment
        experiment = rows["Experiment"].str.replace(r"^[A-Z]\. ", "", regex=True)
        bare = ~labels.str.contains(r"[a-z]{3}")
        labels = labels.where(~bare, experiment + " = " + labels)
    return {"tested": len(rows), "passed": labels[passed].tolist(), "rows": rows}


@dataclass
class Step:
    name: str
    notebooks: list
    kind: str                 # milestone, tuning, check or work
    detail: str
    score: str = ""
    kept: bool = False


def timeline():
    if not TIMELINE.is_file():
        return []
    titles = notebook_titles()
    plan = pd.read_csv(TIMELINE, dtype=str).fillna("")
    compared = comparison()
    steps = []
    for row in plan.itertuples(index=False):
        numbers = notebook_numbers(row.Notebooks)
        named = [titles[n] for n in numbers if n in titles]
        detail, score, kept = "; ".join(named), "", row.Kind != "tuning"

        if row.Kind == "milestone" and "|" in row.Results:
            folder, model = row.Results.split("|")
            value = mean_accuracy(folder, model)
            score = f"{value:.1%}" if value is not None else ""
            if folder == "final_comparison" and compared is not None:
                changes = settings("qcnn_final_confirmation")["models"][model]["changes"]
                kept_settings = ", ".join(f"{k} = {v}" for k, v in changes.items()) or "none"
                detail += f". Settings kept from tuning: {kept_settings}. {compared.test_folds}."

        elif row.Kind == "tuning":
            parts = []
            for folder in filter(None, row.Results.split(";")):
                found = decisions(folder)
                if found is None:
                    continue
                passed = ", ".join(found["passed"]) if found["passed"] else "none passed"
                parts.append(f"{found['tested']} tested, {'passed: ' + passed if found['passed'] else passed}")
                kept = kept or bool(found["passed"])
            detail = " · ".join(f"{title} ({part})" for title, part in zip(named, parts)) if len(parts) == len(named) \
                else detail + (". " + "; ".join(parts) if parts else "")

        elif row.Kind == "check" and compared is not None:
            p_value = compared.tests.loc[compared.final, "p value"]
            unseen = unseen_ethnicity()
            detail += f". No significant difference between groups (p = {p_value:.2f})"
            if unseen is not None:
                worst = unseen.loc[unseen["Change"].idxmin()]
                detail += f"; a group never seen in training loses at most {abs(worst['Change']) * 100:.1f} points ({worst['Ethnicity']})"

        steps.append(Step(row.Step, numbers, row.Kind, detail, score, kept))
    return steps
