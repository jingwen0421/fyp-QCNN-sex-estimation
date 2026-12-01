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


class AppErrorHandling(unittest.TestCase):
    def run_estimate(self, **inputs):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=120)
        app.session_state["page"] = "Sex estimation"
        for key, value in inputs.items():
            app.session_state[key] = value
        app.run()
        next(b for b in app.button if b.label == "Estimate sex").click().run()
        return app

    def test_missing_measurement_shows_a_message(self):
        app = self.run_estimate(input_0=41.0, input_1=35.0, input_2=25.0)
        self.assertFalse(app.exception)
        self.assertIn("Enter all four measurements first.", [e.value for e in app.error])

    def test_unusual_measurement_shows_a_warning(self):
        app = self.run_estimate(input_0=80.0, input_1=35.0, input_2=25.0, input_3=30.0)
        self.assertFalse(app.exception)
        self.assertTrue(any("Outside the range seen in training" in w.value for w in app.warning))

    def test_upload_without_required_columns_shows_a_message(self):
        from streamlit.testing.v1 import AppTest
        app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=120)
        app.session_state["page"] = "Sex estimation"
        app.session_state["cleaned_data"] = pd.DataFrame({"Gender": ["M"], "Age": [30]})
        app.session_state["estimate_source"] = "Pick from uploaded data"
        app.run()
        self.assertFalse(app.exception)
        self.assertTrue(any("has no column for" in e.value for e in app.error))


if __name__ == "__main__":
    unittest.main()
