"""Loading the skull measurement workbook and building the folds used across the notebooks."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT = Path(__file__).resolve().parent
WORKBOOK = PROJECT.parent / "Orbital, Nasal and Craniofacial Class Pattern.xls"

FEATURES = [
    "Ec-Dc Orbital Width",
    "REc-RDc Right Orbital Width",
    "LEc-LDc Left Orbital Width",
    "UMo-Lmo Orbital Height",
    "RUMo-RLMo Right Orbital Height",
    "LUMo-LLMo Left Orbital Height",
    "RAI-LAI Nasal Width",
    "Rh-Ns Nasal Height",
]
LABELS = {"F": 0, "M": 1}

# The original experiment file, and the re-saved copy checked on 26 Nov 2026. Same data.
VERIFIED_WORKBOOKS = {
    "767a3388ea38ddd04501c4bd4a838a32ee0f0f77fc649f27e03b6695b824c93b",
    "0d1f93059416cf3c763fc52d9f1492044db4811b1de1cd0b4f71fbaec351adbc",
}


@dataclass
class Dataset:
    table: pd.DataFrame          # the whole sheet, column names tidied
    measurements: pd.DataFrame   # the eight measurements
    y: np.ndarray                # 0 = female, 1 = male
    ethnicity: np.ndarray        # "CHINESE", "INDIAN" or "MALAY"
    groups: np.ndarray           # records with identical measurements share a group
    sha256: str

    @property
    def X(self):
        return self.measurements.to_numpy(dtype=float)


def check_workbook(path=WORKBOOK, expected=None):
    """Stop if the workbook is not one of the checked versions (or the version a saved split used)."""
    sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if sha256 != expected and sha256 not in VERIFIED_WORKBOOKS:
        raise ValueError("The workbook is not a verified version. Check the data first.")
    if expected and sha256 != expected and expected not in VERIFIED_WORKBOOKS:
        raise ValueError("The workbook differs from the one the saved split was made from.")
    return sha256


def load_dataset(path=WORKBOOK, expected=None):
    sha256 = check_workbook(path, expected)
    table = pd.read_excel(path, sheet_name="Raw Data", engine="calamine")
    table.columns = table.columns.str.replace(r"\s+", " ", regex=True).str.strip()

    measurements = table[FEATURES].apply(pd.to_numeric, errors="raise")
    y = table["Gender"].astype("string").str.strip().map(LABELS)
    if y.isna().any() or not np.isfinite(measurements.to_numpy(dtype=float)).all():
        raise ValueError("Every record needs a sex label and eight numeric measurements.")
    ethnicity = table["Ethnicity"].astype("string").str.strip().str.upper().astype(str).to_numpy()
    groups = measurements.groupby(FEATURES, sort=False, dropna=False).ngroup().to_numpy()
    return Dataset(table, measurements, y.astype(int).to_numpy(), ethnicity, groups, sha256)


# The updated workbook from the collaborators (16 Dec 2026): 93 more records, 48 corrected, and new measurements.
# It is loaded separately so the original results and the app stay tied to the original workbook.
UPDATED_WORKBOOK = PROJECT.parent / "Orbital_Nasal_Craniofacial_Updated_Objective1_2026-12-16.xlsx"
UPDATED_SHA256 = "7ddc1a44820eacae9f4843d9727dedf3b3572b431017f22cc5fb7424fe0ff729"
CIRCUMFERENCES = ["Orbital Cf Orbital Circumference", "Piriform Aperture Cf Nasal Circumference"]


def load_updated_dataset(path=UPDATED_WORKBOOK):
    """The updated workbook. measurements holds the eight FEATURES (same names as before) and then CIRCUMFERENCES."""
    sha256 = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if sha256 != UPDATED_SHA256:
        raise ValueError("The updated workbook is not the checked version of 16 Dec 2026. Check the data first.")
    table = pd.read_excel(path, sheet_name="Raw Data", engine="calamine")
    table.columns = table.columns.str.replace(r"\s+", " ", regex=True).str.strip()
    table = table.rename(columns={"Rh-Ns Nasal Apperture Height": "Rh-Ns Nasal Height"})

    columns = FEATURES + CIRCUMFERENCES
    measurements = table[columns].apply(pd.to_numeric, errors="raise")
    y = table["Gender"].astype("string").str.strip().map(LABELS)
    if y.isna().any() or not np.isfinite(measurements.to_numpy(dtype=float)).all():
        raise ValueError("Every record needs a sex label and numeric measurements.")
    ethnicity = table["Ethnicity"].astype("string").str.strip().str.upper().astype(str).to_numpy()
    groups = measurements.groupby(columns, sort=False, dropna=False).ngroup().to_numpy()
    return Dataset(table, measurements, y.astype(int).to_numpy(), ethnicity, groups, sha256)


def first_inner_fold(rows, labels, groups, seed=42):
    """Split training rows into fitting and validation rows: the first fold of a grouped 5-fold split."""
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    fit_part, val_part = next(inner.split(rows, labels[rows], groups[rows]))
    fit_rows, val_rows = rows[fit_part], rows[val_part]
    assert not set(groups[fit_rows]) & set(groups[val_rows])
    return fit_rows, val_rows


def notebook14_folds():
    """Test fold of every record in the five-fold cross-validation of notebook 14."""
    saved = pd.read_csv(PROJECT / "results" / "ethnicity_evaluation" / "cross_validated_predictions.csv")
    return saved["fold"].to_numpy()


def validation_splits(fold_of, y, groups):
    """Fitting and validation rows inside each training fold. The test folds are never touched."""
    return [first_inner_fold(np.flatnonzero(fold_of != fold), y, groups) for fold in range(5)]


def confirmation_folds(y, ethnicity, groups, seeds=(101, 102, 103)):
    """The 15 test folds of notebook 23: grouped 5-fold splits by sex and ethnicity, three repeats."""
    strata = np.char.add(y.astype(str), ethnicity)
    folds = []
    for repeat, seed in enumerate(seeds):
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (train_rows, test_rows) in enumerate(splitter.split(strata, strata, groups)):
            assert not set(groups[train_rows]) & set(groups[test_rows])
            fit_rows, val_rows = first_inner_fold(train_rows, y, groups)
            folds.append({"Repeat": repeat, "Fold": fold, "train": train_rows, "test": test_rows,
                          "fit": fit_rows, "val": val_rows})
    return folds
