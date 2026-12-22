"""Batch estimation: run the final QCNN on every record of an uploaded file.

Only the record number, recorded sex and ethnicity (if present), the four measurements and the
estimate are kept. Other columns, such as case or autopsy numbers, are never copied into the results."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from craniolab.measurements import find_column

SEX = {"M": "Male", "F": "Female"}
# In the dataset the overall orbital width and height are exactly the averages of the right and left
# values, so a file with only the two sides can still be estimated.
SIDES = {"Ec-Dc Orbital Width": ("REc-RDc Right Orbital Width", "LEc-LDc Left Orbital Width"),
         "UMo-Lmo Orbital Height": ("RUMo-RLMo Right Orbital Height", "LUMo-LLMo Left Orbital Height")}
# Other headings used for the same measurement (the updated workbook of 16 Dec 2026 names nasal height this way).
ALIASES = {"Rh-Ns Nasal Height": ("Rh-Ns Nasal Apperture Height", "Rh-Ns Nasal Aperture Height")}


@dataclass
class Batch:
    table: pd.DataFrame        # one row per record that could be estimated
    skipped: int               # records with a missing or non-positive measurement
    missing_columns: list      # model inputs the file has no column for
    agreement: dict | None     # metrics against the recorded sex, if the file has one
    confusion: pd.DataFrame | None


def recorded_sex(table):
    column = find_column(table, "Gender") or find_column(table, "Sex")
    if column is None:
        return None
    return table[column].astype("string").str.strip().str.upper().str[:1].map(SEX)


def input_values(table, name):
    """One model input as numbers: its own column; where that is absent or blank, the average of right and left."""
    column = next(filter(None, (find_column(table, n) for n in (name, *ALIASES.get(name, ())))), None)
    values = None if column is None else pd.to_numeric(table[column], errors="coerce")
    sides = [find_column(table, side) for side in SIDES.get(name, ())]
    if sides and all(sides):
        pair = table[sides].apply(pd.to_numeric, errors="coerce")
        average = pair.where(pair > 0).mean(axis=1, skipna=False)  # both sides are needed for an average
        blank = None if column is None else table[column].isna()
        values = average if values is None else values.where(~blank, average)
    return values


def estimate_file(table, model):
    """table: the uploaded file; model: craniolab.model.FinalQCNN."""
    found = {label: input_values(table, name) for name, label in model.inputs.items()}
    missing = [label for label, column in found.items() if column is None]
    if missing:
        return Batch(pd.DataFrame(), len(table), missing, None, None)

    values = pd.DataFrame(found)
    usable = values.notna().all(axis=1) & (values > 0).all(axis=1)

    out = pd.DataFrame({"Record": np.arange(1, len(table) + 1)}, index=table.index)
    sex = recorded_sex(table)
    if sex is not None:
        out["Recorded sex"] = sex
    ethnicity = find_column(table, "Ethnicity")
    if ethnicity is not None:
        out["Ethnicity"] = table[ethnicity].astype("string").str.strip().str.title()
    out = out.join(values.round(2))[usable]

    measured = values[usable].to_numpy(float)
    probability = model.probability(model.scaler.transform(measured)) if len(measured) else np.array([])
    out["Model output"] = probability.round(4)
    out["Estimated sex"] = np.where(probability >= model.threshold, "Male", "Female")
    outside = (measured < model.low) | (measured > model.high)
    out["Outside training range"] = ["" if not row.any() else ", ".join("ABCD"[i] for i in np.flatnonzero(row)) for row in outside]

    agreement = confusion = None
    if sex is not None and out["Recorded sex"].notna().any():
        known = out[out["Recorded sex"].notna()]
        out["Agrees"] = np.where(out["Recorded sex"].isna(), "", np.where(out["Recorded sex"] == out["Estimated sex"], "Yes", "No"))
        actual, estimated = known["Recorded sex"], known["Estimated sex"]
        agreement = {"Records": len(known),
                     "Macro F1": f1_score(actual, estimated, average="macro"),
                     "Accuracy": accuracy_score(actual, estimated),
                     "Female recall": recall_score(actual, estimated, pos_label="Female", zero_division=0),
                     "Male recall": recall_score(actual, estimated, pos_label="Male", zero_division=0)}
        labels = ["Female", "Male"]
        confusion = pd.DataFrame(confusion_matrix(actual, estimated, labels=labels), index=labels, columns=labels)
    return Batch(out.reset_index(drop=True), int((~usable).sum()), [], agreement, confusion)
