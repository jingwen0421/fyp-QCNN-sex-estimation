"""Measurement names and reading an uploaded measurement file."""

from io import BytesIO

import pandas as pd

from dataset import FEATURES

LABELS = dict(zip(FEATURES, [
    "Overall orbital width", "Right orbital width", "Left orbital width",
    "Overall orbital height", "Right orbital height", "Left orbital height",
    "Nasal width", "Nasal height",
]))


def column_lookup(table):
    """Column names with spacing and case ignored, so "Ec-Dc\\nOrbital Width" still matches."""
    return {" ".join(str(column).split()).casefold(): column for column in table.columns}


def find_column(table, name):
    return column_lookup(table).get(" ".join(name.split()).casefold())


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
    return table
