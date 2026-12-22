"""Unit tests for the data loader, the saved QCNN, uploads and the results reader, including error handling.

Run from the project folder:  python -m unittest discover tests
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from dataset import FEATURES, check_workbook, confirmation_folds, load_dataset  # noqa: E402


class DataLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset()

    def test_dataset_has_expected_records(self):
        self.assertEqual(len(self.data.y), 1042)
        self.assertEqual(list(self.data.measurements.columns), FEATURES)
        self.assertEqual(int((self.data.y == 1).sum()), 587)
        self.assertEqual(int((self.data.y == 0).sum()), 455)
        self.assertEqual(sorted(set(self.data.ethnicity)), ["CHINESE", "INDIAN", "MALAY"])

    def test_unverified_workbook_is_rejected(self):
        with tempfile.NamedTemporaryFile(suffix=".xls") as fake:
            fake.write(b"not the real workbook")
            fake.flush()
            with self.assertRaises(ValueError):
                check_workbook(fake.name)

    def test_test_folds_keep_identical_records_together(self):
        folds = confirmation_folds(self.data.y, self.data.ethnicity, self.data.groups)
        self.assertEqual(len(folds), 15)
        for repeat in range(3):
            tested = np.concatenate([f["test"] for f in folds if f["Repeat"] == repeat])
            self.assertEqual(sorted(tested), list(range(1042)))  # every record tested once per repeat
        for fold in folds:
            self.assertFalse(set(self.data.groups[fold["train"]]) & set(self.data.groups[fold["test"]]))


class SavedModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from craniolab.model import FinalQCNN
        cls.model = FinalQCNN()
        cls.ranges = pd.read_csv(PROJECT / "results" / "final_qcnn" / "input_summary.csv", index_col="Measurement")

    def typical(self, sex):
        return {name: float(self.ranges.loc[name, f"{sex} average"]) for name in self.model.inputs}

    def test_model_has_four_inputs_and_24_parameters(self):
        self.assertEqual(len(self.model.inputs), 4)
        self.assertEqual(self.model.weights.size, 24)

    def test_average_skulls_are_classified_correctly(self):
        self.assertEqual(self.model.predict(self.typical("Female")).label, "Female")
        self.assertEqual(self.model.predict(self.typical("Male")).label, "Male")

    def test_output_is_a_probability(self):
        result = self.model.predict(self.typical("Male"))
        self.assertTrue(0 <= result.probability_male <= 1)
        self.assertEqual(set(result.influence), set(self.model.inputs))

    def test_negative_or_missing_value_is_rejected(self):
        values = self.typical("Male")
        for bad in (-1.0, 0.0, float("nan")):
            with self.subTest(value=bad):
                values[next(iter(values))] = bad
                with self.assertRaises(ValueError):
                    self.model.predict(values)

    def test_value_outside_training_range_is_flagged(self):
        values = self.typical("Male")
        name = next(iter(values))
        values[name] = 200.0
        result = self.model.predict(values)
        self.assertIn(name, result.outside_range)
        self.assertIn(result.label, ("Female", "Male"))  # an estimate is still given, with a warning


class Uploads(unittest.TestCase):
    def test_csv_upload_is_read_and_tidied(self):
        from craniolab.measurements import read_upload
        table = read_upload("a.csv", b'"Ec-Dc\nOrbital Width",Gender\n41.2, M \n')
        self.assertEqual(list(table.columns), ["Ec-Dc Orbital Width", "Gender"])
        self.assertEqual(table.loc[0, "Gender"], "M")

    def test_empty_upload_is_rejected(self):
        from craniolab.measurements import read_upload
        with self.assertRaises(ValueError):
            read_upload("a.csv", b"Ec-Dc Orbital Width,Gender\n")

    def test_duplicate_headings_are_rejected(self):
        from craniolab.measurements import read_upload
        with self.assertRaises(ValueError):
            read_upload("a.csv", b"Nasal Width,nasal  width\n1,2\n")

    def test_damaged_excel_file_raises_an_error(self):
        from craniolab.measurements import read_upload
        with self.assertRaises(Exception):
            read_upload("a.xlsx", b"this is not an excel file")


class ResultsReader(unittest.TestCase):
    def test_missing_result_file_returns_none(self):
        from craniolab import results
        self.assertIsNone(results.table("final_comparison", "no_such_file.csv"))
        self.assertIsNone(results.settings("no_such_folder"))

    def test_comparison_shows_one_qcnn_and_the_classical_models(self):
        from craniolab import results
        compared = results.comparison()
        self.assertEqual(list(compared.models["Type"]).count("Quantum"), 1)
        self.assertEqual(compared.final, "Tuned QCNN")


class BatchEstimation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from craniolab.measurements import read_upload
        from craniolab.model import FinalQCNN
        from dataset import WORKBOOK
        cls.model = FinalQCNN()
        cls.table = read_upload(WORKBOOK.name, WORKBOOK.read_bytes())

    def estimate(self, table):
        from craniolab.batch import estimate_file
        return estimate_file(table, self.model)

    def test_every_record_is_estimated_with_the_saved_model(self):
        batch = self.estimate(self.table)
        self.assertEqual(len(batch.table), 1042)
        self.assertEqual(batch.skipped, 0)
        first = self.table.iloc[[0]]
        values = {name: float(first[name].iloc[0]) for name in self.model.inputs}
        self.assertAlmostEqual(batch.table["Model output"].iloc[0], self.model.predict(values).probability_male, places=4)

    def test_only_measurements_and_estimates_are_kept(self):
        # Recorded sex, ethnicity and case numbers in the file are neither used nor shown.
        self.assertEqual(list(self.estimate(self.table).table.columns),
                         ["Case", *self.model.inputs.values(), "Model output", "Estimated sex", "Outside training range", "One side only",
                          "Right and left very different", "Average does not match right and left"])

    def test_missing_column_is_reported(self):
        batch = self.estimate(self.table.drop(columns=["Rh-Ns Nasal Height"]))
        self.assertEqual(batch.missing_columns, ["Nasal height"])
        self.assertTrue(batch.table.empty)

    def test_overall_orbit_is_averaged_from_right_and_left(self):
        from craniolab.batch import SIDES
        full = self.estimate(self.table.head(20))
        sides_only = self.estimate(self.table.head(20).drop(columns=list(SIDES)))
        self.assertEqual(sides_only.missing_columns, [])
        self.assertTrue(np.allclose(sides_only.table["Model output"], full.table["Model output"]))
        self.assertTrue((sides_only.table["One side only"] == "").all())
        no_width = self.table.head(20).drop(columns=list(SIDES) + ["LEc-LDc Left Orbital Width", "REc-RDc Right Orbital Width"])
        self.assertEqual(self.estimate(no_width).missing_columns, ["Average orbital width"])

    def test_one_side_alone_is_used_and_marked(self):
        from craniolab.batch import SIDES
        rows = self.table.head(20)
        right = [pair[0] for pair in SIDES.values()]
        left_only = self.estimate(rows.drop(columns=list(SIDES) + right))
        self.assertEqual(left_only.missing_columns, [])
        self.assertTrue((left_only.table["One side only"] == "A (left), B (left)").all())
        as_average = rows.assign(**{name: rows[pair[1]] for name, pair in SIDES.items()})
        self.assertTrue(np.allclose(left_only.table["Model output"], self.estimate(as_average).table["Model output"]))

    def test_very_different_sides_are_marked(self):
        from craniolab.batch import SIDES, estimate_file
        width, height = SIDES
        rows = self.table.head(3).drop(columns=list(SIDES)).copy()
        rows[SIDES[width][0]], rows[SIDES[width][1]] = [44.0, 44.0, 30.0], [42.0, 41.9, 54.0]
        rows[SIDES[height][0]], rows[SIDES[height][1]] = 36.0, 35.0
        batch = estimate_file(rows, self.model, {width: 2.0, height: 2.0})
        self.assertEqual(list(batch.table["Right and left very different"]), ["", "A", "A"])  # the limit itself is fine
        self.assertEqual(batch.skipped, 0)  # still estimated
        given = estimate_file(rows.assign(**{width: 43.0, height: 35.5}), self.model, {width: 2.0, height: 2.0}).table
        self.assertEqual(list(given["Right and left very different"]), ["", "A", "A"])  # also checked when the average is given
        self.assertEqual(list(given["Average does not match right and left"]), ["", "", "A"])  # 42.95 against 43.0 is only rounding

    def test_everyday_headings_give_the_same_estimates(self):
        from craniolab.batch import SIDES
        from craniolab.measurements import LABELS
        rows = self.table.head(20)
        plain = rows[list(LABELS)].rename(columns=lambda name: LABELS[name].replace("Overall ", "") + " (mm)")
        expected = list(self.estimate(rows).table["Model output"])
        self.assertEqual(list(self.estimate(plain).table["Model output"]), expected)
        sides_only = plain.drop(columns=["orbital width (mm)", "orbital height (mm)"])
        for got, want in zip(self.estimate(sides_only).table["Model output"], expected):
            self.assertAlmostEqual(got, want, places=3)

    def test_similar_headings_are_not_guessed(self):
        from craniolab.measurements import measurement_of, read_upload
        for heading in ("Orbital Cf Orbital Circumference", "Orbital width index", "Orbital width (cm)", "Width",
                        "LEc-LDc Orbital Width", "Right nasal width"):
            self.assertIsNone(measurement_of(heading), heading)
        with self.assertRaisesRegex(ValueError, "More than one column for nasal width"):
            read_upload("a.csv", b"Nasal width,Nasal breadth\n26,27\n")

    def test_template_can_be_filled_with_averages_or_with_right_and_left(self):
        from craniolab.measurements import LABELS, read_upload
        heading = ",".join(label.replace("Overall", "Average") for label in LABELS.values())
        table = read_upload("a.csv", (heading + "\n42,,,36,,,26,32\n,43,41,,36.5,35.5,26,32\n").encode())
        batch = self.estimate(table)
        self.assertEqual(batch.skipped, 0)
        self.assertEqual(batch.table["Model output"].nunique(), 1)

    def test_blank_overall_orbit_is_averaged_and_typing_mistakes_are_skipped(self):
        from craniolab.batch import SIDES
        from craniolab.explorer import uploaded_records
        full = self.estimate(self.table.head(3))
        blank = self.table.head(3).copy()
        blank[list(SIDES)] = np.nan
        filled = self.estimate(blank)
        self.assertEqual(filled.skipped, 0)
        self.assertTrue(np.allclose(filled.table["Model output"], full.table["Model output"]))
        self.assertEqual(len(uploaded_records(blank, list(self.model.inputs))), 3)
        blank.loc[blank.index[0], "LEc-LDc Left Orbital Width"] = np.nan
        one_side = self.estimate(blank)
        self.assertEqual(one_side.skipped, 0)
        self.assertEqual(list(one_side.table["One side only"]), ["A (right)", "", ""])
        self.assertEqual(uploaded_records(blank, list(self.model.inputs))[0]["sides"][0][1], None)
        for value, skipped in ((-5, 1), (0, 1), ("abc", 1), ("-", 0), (" ", 0)):  # a mistake is not a missing side
            typed = blank.astype({"LEc-LDc Left Orbital Width": object})
            typed.loc[typed.index[0], "LEc-LDc Left Orbital Width"] = value
            for table in (typed, typed.astype({"LEc-LDc Left Orbital Width": "string"})):  # as an upload reads it
                with self.subTest(value=value):
                    result = self.estimate(table)
                    self.assertEqual(result.skipped, skipped)
                    if not skipped:
                        self.assertEqual(result.table["One side only"].iloc[0], "A (right)")

    def test_updated_workbook_nasal_height_heading_is_accepted(self):
        full = self.estimate(self.table.head(20))
        renamed = self.estimate(self.table.head(20).rename(columns={"Rh-Ns Nasal Height": "Rh-Ns Nasal Apperture Height"}))
        self.assertEqual(renamed.missing_columns, [])
        self.assertTrue(np.allclose(renamed.table["Model output"], full.table["Model output"]))

    def test_missing_value_is_skipped_and_unusual_value_flagged(self):
        table = self.table.head(3).copy()
        first, last = "RAI-LAI Nasal Width", list(self.model.inputs)[-1]
        table.loc[table.index[0], first] = None
        table.loc[table.index[1], last] = 200.0
        batch = self.estimate(table)
        self.assertEqual(batch.skipped, 1)
        self.assertEqual(list(batch.table["Case"]), [2, 3])
        self.assertEqual(batch.table["Outside training range"].iloc[0], "D")

    def test_recorded_sex_does_not_change_the_estimates(self):
        full = self.estimate(self.table.head(5))
        without = self.estimate(self.table.head(5).drop(columns=["Gender", "Ethnicity"]))
        self.assertTrue(full.table.equals(without.table))

    def test_batch_page_shows_the_results(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=180)
        app.session_state["page"] = "Batch"
        app.session_state["cleaned_data"] = self.table
        app.session_state["batch"] = self.estimate(self.table)
        app.session_state["dataset_key"] = ("data.xls", "not the project file")
        app.run()
        self.assertFalse(app.exception)
        text = " ".join(str(m.value) for m in app.markdown)
        self.assertIn("1,042 cases", text)
        self.assertNotIn("recorded", text.lower())

    def test_other_file_layouts_give_the_same_estimate(self):
        import io
        from craniolab.measurements import read_upload
        heading, row = "Orbital width,Orbital height,Nasal width,Nasal height\n", "42.5,36,26,32\n"
        expected = self.estimate(read_upload("a.csv", (heading + row).encode())).table["Model output"].tolist()
        files = {
            "semicolons": (heading + row).replace(",", ";").encode(),
            "semicolons and decimal commas": (heading.replace(",", ";") + "42,5;36,0;26,0;32,0\n").encode(),
            "tabs, saved as Unicode text": (heading + row).replace(",", "\t").encode("utf-16"),
            "accents in an older encoding": ("Name," + heading + "Zoë," + row).encode("cp1252"),
            "title and blank line above": ("Skull study: nasal width and more\n\n" + heading + row).encode(),
            "units typed in": (heading + "42.5 mm,36mm,26 MM,32 mm.\n").encode(),
            "separator at the end of each row": (heading + row.replace("\n", ",\n")).encode(),
        }
        for name, contents in files.items():
            with self.subTest(name):
                batch = self.estimate(read_upload("a.csv", contents))
                self.assertEqual((batch.missing_columns, batch.skipped), ([], 0))
                self.assertEqual(batch.table["Model output"].tolist(), expected)
        table = read_upload("a.csv", (heading + row).encode())
        for title_rows in (0, 3):
            with self.subTest("Excel, second sheet", title_rows=title_rows):
                file = io.BytesIO()
                with pd.ExcelWriter(file) as workbook:
                    pd.DataFrame({"Notes": ["measured in 2026"]}).to_excel(workbook, sheet_name="Info", index=False)
                    table.to_excel(workbook, sheet_name="Data", index=False, startrow=title_rows)
                    if title_rows:
                        workbook.sheets["Data"].cell(1, 1, "Skull measurements")
                self.assertEqual(self.estimate(read_upload("a.xlsx", file.getvalue())).table["Model output"].tolist(), expected)

    def test_rows_that_do_not_fit_the_headings(self):
        from craniolab.measurements import read_upload
        heading = b"Orbital width,Orbital height,Nasal width,Nasal height\n"
        table = read_upload("a.csv", heading + b"42,36,26,32\n40,35,25,29,\n41,35,25,30,,\n")
        self.assertEqual(table["Orbital width"].tolist(), [42, 40, 41])
        self.assertEqual(table["Nasal height"].tolist(), [32, 29, 30])
        with self.assertRaisesRegex(ValueError, "Case 2 has more values"):
            read_upload("a.csv", heading + b"42,36,26,32\n42,5,36,26,32\n")

    def test_values_in_other_units_are_not_taken_as_millimetres(self):
        from craniolab.measurements import read_upload
        batch = self.estimate(read_upload("a.csv", b"Orbital width,Orbital height,Nasal width,Nasal height\n4.2 cm,36,26,32\n"))
        self.assertEqual((len(batch.table), batch.skipped), (0, 1))

    def test_skipped_cases_say_which_and_why(self):
        from craniolab.measurements import read_upload
        table = read_upload("a.csv", b"Orbital width,Right orbital height,Left orbital height,Nasal width,Nasal height\n"
                                     b"42,36,36,26,32\n42,36,36,26,\n42,,,0,32\n42,abc,36,26,-\n42,36,,26,32\n")
        batch = self.estimate(table)
        height = self.model.inputs["UMo-Lmo Orbital Height"].lower()
        self.assertEqual(batch.problems[["Case", "Skipped because"]].values.tolist(), [
            [2, "nasal height missing"], [3, f"{height} missing; nasal width not a positive number"],
            [4, f"{height} not a positive number; nasal height missing"]])
        saved = batch.download()
        self.assertEqual(list(saved["Case"]), [1, 2, 3, 4, 5])
        self.assertEqual(list(saved["Estimated sex"].notna()), [True, False, False, False, True])
        self.assertNotIn("Skipped because", self.estimate(table.head(1)).download())  # only when something was skipped

    def test_unreadable_file_clears_the_results_of_the_file_before(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=180)
        app.session_state["page"] = "Batch"
        app.run()
        for name, contents, shown in (("good.csv", b"Orbital width,Orbital height,Nasal width,Nasal height\n42,36,26,32\n", True),
                                      ("bad.xlsx", b"not an excel file", False)):
            app.file_uploader[0].set_value((name, contents, "text/csv")).run()
            self.assertFalse(app.exception)
            self.assertEqual("batch" in app.session_state, shown, name)
            self.assertEqual(len(app.error), 0 if shown else 1, name)


class AppErrorHandling(unittest.TestCase):
    def test_upload_without_required_columns_still_shows_the_estimate_page(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=180)
        app.session_state["page"] = "Estimate"
        app.session_state["cleaned_data"] = pd.DataFrame({"Gender": ["M"], "Age": [30]})
        app.run()
        self.assertFalse(app.exception)

    def test_missing_result_files_show_a_message(self):
        from unittest import mock
        from craniolab import explorer
        with mock.patch.object(explorer, "FILES", ["no_such_folder/summary.csv"]):
            self.assertIsNone(explorer.payload())

    def test_estimate_page_checks_values_before_estimating(self):
        template = (PROJECT / "craniolab" / "explorer.html").read_text()
        self.assertIn("Enter a positive number for all four measurements first.", template)
        self.assertIn("Outside the range seen in training", template)


if __name__ == "__main__":
    unittest.main()
