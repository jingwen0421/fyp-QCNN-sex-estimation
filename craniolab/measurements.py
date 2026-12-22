"""Measurement names and reading an uploaded measurement file."""

import re
from io import BytesIO

import pandas as pd

from dataset import FEATURES

LABELS = dict(zip(FEATURES, [
    "Overall orbital width", "Right orbital width", "Left orbital width",
    "Overall orbital height", "Right orbital height", "Left orbital height",
    "Nasal width", "Nasal height",
]))

# Everyday headings are accepted as well as the workbook's own ones, such as "Right orbital width (mm)" or
# "Nasal breadth". A heading only counts if every word in it is understood, so "Orbital circumference",
# "Orbital width index" or a width in cm is never taken for one of the measurements.
SAME_WORD = {"orbit": "orbital", "breadth": "width", "r": "right", "l": "left", "mm": "", "average": "", "avg": "",
             "mean": "", "overall": "", "aperture": "", "apperture": ""}
CODES = {name.split()[0].casefold(): name for name in FEATURES}  # "rec-rdc" and so on
WORDS = {frozenset(name.casefold().split()[1:]): name for name in FEATURES}


def measurement_of(heading):
    """Which of FEATURES a column heading stands for, or None."""
    text = str(heading).casefold()
    named = [name for code, name in CODES.items() if re.search(rf"(?<![a-z]){code}(?![a-z])", text)]
    for code in CODES:
        text = re.sub(rf"(?<![a-z]){code}(?![a-z])", " ", text)
    words = frozenset(SAME_WORD.get(word, word) for word in re.findall(r"[a-z0-9]+", text)) - {""}
    if len(named) > 1 or not words:
        return named[0] if len(named) == 1 else None
    found = WORDS.get(words)
    return None if named and named[0] != found else found  # a code and words that disagree: do not guess


def column_lookup(table):
    """Column names with spacing and case ignored, so "Ec-Dc\\nOrbital Width" still matches."""
    return {" ".join(str(column).split()).casefold(): column for column in table.columns}


def find_column(table, name):
    """The column for a measurement: its exact heading first, then an everyday one."""
    exact = column_lookup(table).get(" ".join(name.split()).casefold())
    if exact is not None or name not in FEATURES:
        return exact
    matches = [column for column in table.columns if measurement_of(column) == name]
    if len(matches) > 1:
        raise ValueError(f"More than one column for {LABELS[name].lower()}: {', '.join(map(str, matches))}. Keep only one.")
    return matches[0] if matches else None


def read_upload(name, contents):
    """Read a CSV or Excel upload (the "Raw Data" sheet if there is one) and tidy headings and text."""
    buffer = BytesIO(contents)
    if name.lower().endswith(".csv"):
        table = pd.read_csv(buffer)
    else:
        with pd.ExcelFile(buffer, engine="calamine") as workbook:
            sheet = "Raw Data" if "Raw Data" in workbook.sheet_names else 0
            table = pd.read_excel(workbook, sheet_name=sheet)

    table.columns = table.columns.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    for column in table.select_dtypes(include=["object", "string"]).columns:
        table[column] = table[column].astype("string").str.strip()

    if table.empty:
        raise ValueError("The file contains no measurement records.")
    names = [column.casefold() for column in table.columns]
    if len(set(names)) != len(names):
        raise ValueError("The file contains duplicate column headings.")
    for name in FEATURES:
        find_column(table, name)  # stops if two columns stand for the same measurement
    return table
