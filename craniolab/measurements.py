"""Measurement names and reading an uploaded measurement file."""

import csv
import re
from io import BytesIO, StringIO
from itertools import islice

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


HEADING_ROWS = 20  # how far down a file the headings are looked for, below any title or notes


def headings_found(cells):
    """How many of the four measurements (either side or the average) a row of cells has headings for."""
    names = {measurement_of(cell) for cell in cells if isinstance(cell, str)} - {None}
    return len({frozenset(name.casefold().split()[1:]) - {"right", "left"} for name in names})


def read_csv_upload(contents):
    """A CSV separated by commas, semicolons or tabs, in any encoding Excel saves, with or without a title above."""
    if contents.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = contents.decode("utf-16")
    else:
        try:
            text = contents.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = contents.decode("cp1252", errors="replace")
    best, separator, above = 0, ",", 0  # as an ordinary CSV unless headings are found another way
    for mark in ",;\t":
        for number, row in enumerate(islice(csv.reader(StringIO(text, newline=""), delimiter=mark), HEADING_ROWS)):
            if headings_found(row) > best:
                best, separator, above = headings_found(row), mark, number
    rows = [row for row in csv.reader(StringIO(text, newline=""), delimiter=separator)][above:]
    rows = [row for row in rows if row]  # blank lines
    if not rows:
        raise ValueError("The file contains no measurement records.")
    # Values are kept under their own headings: an empty cell at the end of a row is dropped, but a row with
    # more values than headings (such as 42,5 in a file separated by commas) cannot be matched to them.
    width = len(rows[0])
    for number, row in enumerate(rows[1:], 1):
        if any(cell.strip() for cell in row[width:]):
            raise ValueError(f"Case {number} has more values than there are column headings. "
                             "Check it for an extra separator, or a decimal comma such as 42,5.")
    tidy = StringIO(newline="")
    csv.writer(tidy).writerows(row[:width] for row in rows)
    tidy.seek(0)
    return pd.read_csv(tidy)


def read_excel_upload(contents):
    """The first sheet with the most measurements ("Raw Data" before the others), with or without a title above."""
    with pd.ExcelFile(BytesIO(contents), engine="calamine") as workbook:
        sheets = sorted(workbook.sheet_names, key=lambda sheet: sheet != "Raw Data")
        best, chosen, above = 0, sheets[0], 0
        for sheet in sheets:
            top = pd.read_excel(workbook, sheet_name=sheet, header=None, nrows=HEADING_ROWS)
            for row, cells in enumerate(top.itertuples(index=False)):
                if headings_found(cells) > best:
                    best, chosen, above = headings_found(cells), sheet, row
        return pd.read_excel(workbook, sheet_name=chosen, skiprows=above)


def plain_values(column):
    """Measurements typed as "42 mm" or "42,5" as plain numbers in text; anything else is left as it is."""
    return (column.str.replace(r"\s*mm\.?$", "", regex=True, case=False)
                  .str.replace(r"^(\d+),(\d+)$", r"\1.\2", regex=True))


def read_upload(name, contents):
    """Read a CSV or Excel upload and tidy headings and text."""
    table = read_csv_upload(contents) if name.lower().endswith(".csv") else read_excel_upload(contents)

    table.columns = table.columns.astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    for column in table.select_dtypes(include=["object", "string"]).columns:
        table[column] = table[column].astype("string").str.strip()
        if measurement_of(column):
            table[column] = plain_values(table[column])

    if table.empty:
        raise ValueError("The file contains no measurement records.")
    names = [column.casefold() for column in table.columns]
    if len(set(names)) != len(names):
        raise ValueError("The file contains duplicate column headings.")
    for name in FEATURES:
        find_column(table, name)  # stops if two columns stand for the same measurement
    return table
