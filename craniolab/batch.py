"""Batch estimation: run the final QCNN on every case of an uploaded file.

Only the case's row number, the four measurements and the estimate are kept. Other columns, such as recorded
sex, ethnicity and case or autopsy numbers, are not used and never copied into the results."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from craniolab.measurements import find_column

# In the dataset the overall orbital width and height are exactly the averages of the right and left
# values, so a file with only the two sides can still be estimated. One side alone stands in for the
# average, and the case is marked.
SIDES = {"Ec-Dc Orbital Width": ("REc-RDc Right Orbital Width", "LEc-LDc Left Orbital Width"),
         "UMo-Lmo Orbital Height": ("RUMo-RLMo Right Orbital Height", "LUMo-LLMo Left Orbital Height")}
# Other headings used for the same measurement (the updated workbook of 16 Dec 2026 names nasal height this way).
ALIASES = {"Rh-Ns Nasal Height": ("Rh-Ns Nasal Apperture Height", "Rh-Ns Nasal Aperture Height")}

# Notes on a case that is still estimated; the page and the downloaded file show these columns.
NOTES = ["One side only", "Right and left very different", "Average does not match right and left"]
AVERAGE_TOLERANCE = 0.1  # mm; averages rounded to one decimal can be 0.05 away


@dataclass
class Batch:
    table: pd.DataFrame        # one row per case that could be estimated
    skipped: int               # cases with a missing or non-positive measurement
    missing_columns: list      # model inputs the file has no column for
    problems: pd.DataFrame = field(default_factory=pd.DataFrame)  # the skipped cases, their values and the reason

    def download(self):
        """Every case of the file in its own order; skipped cases have no estimate but say why."""
        if self.problems.empty:
            return self.table
        return pd.concat([self.table, self.problems]).sort_values("Case")[[*self.table.columns, "Skipped because"]]


def numbers(column):
    """A column as plain numbers; text that is not a number becomes a missing value."""
    return pd.Series(pd.to_numeric(column, errors="coerce").to_numpy(dtype=float, na_value=np.nan), index=column.index)


def not_measured(column):
    """Cells left empty, or holding only spaces or a dash."""
    return column.isna() | column.astype("string").str.strip().isin(["", "-", "–", "—"]).fillna(True).astype(bool)


def input_values(table, name):
    """One model input as numbers, and the right and left values it was worked out from (blank where not used).

    The input's own column is used first. Where that is absent or blank: the average of right and left, or
    the one side that was measured. (None, None) if the file has no column for it."""
    column = next(filter(None, (find_column(table, n) for n in (name, *ALIASES.get(name, ())))), None)
    values = None if column is None else numbers(table[column])
    sides = pd.DataFrame(np.nan, index=table.index, columns=["right", "left"])
    columns = {label: find_column(table, heading) for label, heading in zip(("right", "left"), SIDES.get(name, ()))}
    columns = {label: found for label, found in columns.items() if found}
    if columns:
        given = pd.DataFrame({label: ~not_measured(table[found]) for label, found in columns.items()})
        pair = pd.DataFrame({label: numbers(table[found]) for label, found in columns.items()})
        wrong = (given & ~(pair > 0)).any(axis=1)  # a typed value that is not a positive number is a mistake, not a blank
        average = pair.mean(axis=1).mask(wrong)
        blank = pd.Series(True, index=table.index) if column is None else not_measured(table[column])
        values = average if values is None else values.where(~blank, average)
        for label in columns:
            sides[label] = pair[label].where(blank & ~wrong)
    return (None, None) if values is None else (values, sides)


def left_blank(table, name):
    """Cases where nothing at all was entered for a model input: not its own value, nor right or left."""
    headings = (name, *ALIASES.get(name, ()), *SIDES.get(name, ()))
    columns = [column for column in (find_column(table, heading) for heading in headings) if column is not None]
    return pd.DataFrame({column: not_measured(table[column]) for column in columns}).all(axis=1)


def side_values(table, name):
    """The right and left values in the file, whether or not they were needed for the estimate."""
    columns = [find_column(table, heading) for heading in SIDES.get(name, ())] or [None, None]
    pair = pd.DataFrame({label: np.nan if column is None else numbers(table[column])
                         for label, column in zip(("right", "left"), columns)}, index=table.index)
    return pair.where(pair > 0)


def only_side(sides):
    """"right" or "left" for each case where only that side was used, otherwise ""."""
    right, left = sides["right"].notna(), sides["left"].notna()
    return pd.Series(np.select([right & ~left, left & ~right], ["right", "left"], ""), index=sides.index)


def estimate_file(table, model, side_limits=None):
    """table: the uploaded file; model: craniolab.model.FinalQCNN; side_limits: for each orbital input, the
    largest usual difference between right and left in mm (notebook 31)."""
    found = {label: input_values(table, name) for name, label in model.inputs.items()}
    missing = [label for label, (values, _) in found.items() if values is None]
    if missing:
        return Batch(pd.DataFrame(), len(table), missing)

    values = pd.DataFrame({label: column for label, (column, _) in found.items()})
    sides = pd.DataFrame({letter: only_side(pair) for letter, (_, pair) in zip("ABCD", found.values())})
    limits = [(side_limits or {}).get(name, np.inf) for name in model.inputs]
    given = [side_values(table, name) for name in model.inputs]
    apart = pd.DataFrame({letter: (pair["right"] - pair["left"]).abs().round(2) > limit
                          for letter, pair, limit in zip("ABCD", given, limits)})
    unequal = pd.DataFrame({letter: (values[label] - pair.mean(axis=1, skipna=False)).abs().round(2) > AVERAGE_TOLERANCE
                            for letter, pair, label in zip("ABCD", given, values.columns)})
    usable = values.notna().all(axis=1) & (values > 0).all(axis=1)

    out = pd.DataFrame({"Case": np.arange(1, len(table) + 1)}, index=table.index)
    out = out.join(values.round(2))
    reasons = pd.DataFrame({label: np.select([values[label] > 0, left_blank(table, name)],
                                             ["", f"{label.lower()} missing"], f"{label.lower()} not a positive number")
                            for name, label in model.inputs.items()}, index=table.index)
    problems = out[~usable].assign(**{"Skipped because": ["; ".join(filter(None, row)) for row in reasons[~usable].to_numpy()]})
    out = out[usable]

    measured = values[usable].to_numpy(float)
    probability = model.probability(model.scaler.transform(measured)) if len(measured) else np.array([])
    out["Model output"] = probability.round(4)
    out["Estimated sex"] = np.where(probability >= model.threshold, "Male", "Female")
    outside = (measured < model.low) | (measured > model.high)
    out["Outside training range"] = ["" if not row.any() else ", ".join("ABCD"[i] for i in np.flatnonzero(row)) for row in outside]
    out["One side only"] = [", ".join(f"{letter} ({side})" for letter, side in row.items() if side)
                            for row in sides[usable].to_dict("records")]
    for note, marks in ((NOTES[1], apart), (NOTES[2], unequal)):
        out[note] = [", ".join(letter for letter, marked in row.items() if marked) for row in marks[usable].to_dict("records")]

    return Batch(out.reset_index(drop=True), int((~usable).sum()), [], problems.reset_index(drop=True))
