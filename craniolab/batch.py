"""Batch estimation: run the final QCNN on every case of an uploaded file.

Only the case's row number, the four measurements and the estimate are kept. Other columns, such as recorded
sex, ethnicity and case or autopsy numbers, are not used and never copied into the results."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from craniolab.measurements import find_column

# In the dataset the overall orbital width and height are exactly the averages of the right and left
# values, so a file with only the two sides can still be estimated.
SIDES = {"Ec-Dc Orbital Width": ("REc-RDc Right Orbital Width", "LEc-LDc Left Orbital Width"),
         "UMo-Lmo Orbital Height": ("RUMo-RLMo Right Orbital Height", "LUMo-LLMo Left Orbital Height")}
# Other headings used for the same measurement (the updated workbook of 16 Dec 2026 names nasal height this way).
ALIASES = {"Rh-Ns Nasal Height": ("Rh-Ns Nasal Apperture Height", "Rh-Ns Nasal Aperture Height")}


@dataclass
class Batch:
    table: pd.DataFrame        # one row per case that could be estimated
    skipped: int               # cases with a missing or non-positive measurement
    missing_columns: list      # model inputs the file has no column for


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
        return Batch(pd.DataFrame(), len(table), missing)

    values = pd.DataFrame(found)
    usable = values.notna().all(axis=1) & (values > 0).all(axis=1)

    out = pd.DataFrame({"Case": np.arange(1, len(table) + 1)}, index=table.index)
    out = out.join(values.round(2))[usable]

    measured = values[usable].to_numpy(float)
    probability = model.probability(model.scaler.transform(measured)) if len(measured) else np.array([])
    out["Model output"] = probability.round(4)
    out["Estimated sex"] = np.where(probability >= model.threshold, "Male", "Female")
    outside = (measured < model.low) | (measured > model.high)
    out["Outside training range"] = ["" if not row.any() else ", ".join("ABCD"[i] for i in np.flatnonzero(row)) for row in outside]

    return Batch(out.reset_index(drop=True), int((~usable).sum()), [])
