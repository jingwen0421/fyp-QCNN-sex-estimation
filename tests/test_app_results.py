"""Checks that CranioLab shows the saved results, and nothing typed into the code.

Run from the project folder:  python -m unittest discover tests
"""

import json
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
sys.path.insert(0, str(PROJECT))


def run_page(name, **state):
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=180)
    app.session_state["page"] = name
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    return app


class SavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from craniolab import explorer
        cls.summary = pd.read_csv(RESULTS / explorer.FAIR / "app_summary.csv", index_col="Model")
        cls.info = pd.read_csv(RESULTS / explorer.FAIR / "app_model_info.csv", index_col="Model")
        cls.earlier = pd.read_csv(RESULTS / "final_comparison" / "summary.csv", index_col="Model")
        cls.final = "Tuned QCNN"
        cls.data = explorer.payload()

    def test_every_page_renders(self):
        for name in ("Estimate", "Batch"):
            with self.subTest(page=name):
                app = run_page(name)
                self.assertFalse(app.exception, f"{name} raised {app.exception}")
                tabs = [b.label for b in app.button if (b.key or "").startswith("nav_")]
                self.assertEqual(tabs, ["Estimate", "Batch estimate"])

    def test_comparison_shows_final_qcnn_and_classical_models(self):
        shown = {m["name"]: m for m in self.data["models"]}
        for model, row in self.info.iterrows():
            name = "QCNN" if model == self.final else row["Display name"]
            self.assertEqual(name in shown, bool(row["Type"] == "Classical" or row["Final model"]), model)
            if name in shown:
                for metric in self.data["metrics"]:
                    self.assertEqual(shown[name]["mean"][metric], self.summary.loc[model, metric], (model, metric))

    def test_comparison_is_fair(self):
        # Notebook 30: every model has the same four inputs as the QCNN, and the classical models were tuned.
        settings = json.loads((RESULTS / "fair_comparison_original" / "settings.json").read_text())
        from craniolab.model import FinalQCNN
        self.assertEqual(settings["inputs"], list(FinalQCNN().inputs))
        self.assertEqual(set(settings["classical_adopted"]), set(self.info.index[self.info["Type"] == "Classical"]))
        self.assertEqual(len(self.data["models"]), 5)

    def test_fold_scores_agree_with_the_saved_summary(self):
        # The per-fold scores are recomputed from the saved test predictions; their mean must match summary.csv.
        for model in self.data["models"]:
            for metric, values in model["folds"].items():
                self.assertEqual(len(values), 15)
                self.assertAlmostEqual(np.mean(values), model["mean"][metric], places=3, msg=(model["name"], metric))

    def test_tuning_steps_come_from_summaries(self):
        early = pd.read_csv(RESULTS / "baseline_cross_validation" / "summary.csv", header=[0, 1], index_col=0)
        stages = {s["name"]: s for s in self.data["stages"]}
        self.assertEqual(stages["Initial QCNN"]["Macro F1"], early.loc["Initial QCNN", ("Macro F1", "mean")])
        self.assertEqual(stages["Tuned QCNN"]["Macro F1"], self.earlier.loc[self.final, "Macro F1"])
        self.assertAlmostEqual(stages["Tuned QCNN"]["Macro F1"], self.summary.loc[self.final, "Macro F1"])
        self.assertEqual([t["change"] for t in self.data["tuning"] if t["kept"]], ["inputs = 4"])

    def test_page_checks_its_model_against_the_saved_one(self):
        from craniolab.model import FinalQCNN
        model = FinalQCNN()
        for case in self.data["check"]:
            scaled = model.scaler.transform(np.array([case["values"]]))
            self.assertAlmostEqual(case["p"], float(model.probability(scaled)[0]), places=9)
        template = (PROJECT / "craniolab" / "explorer.html").read_text()
        self.assertIn("D.check.filter", template)  # the page compares its own output with these cases

    def test_uploaded_records_can_be_loaded(self):
        from craniolab.explorer import uploaded_records
        from craniolab.measurements import read_upload
        from craniolab.model import FinalQCNN
        from dataset import WORKBOOK
        inputs = list(FinalQCNN().inputs)
        records = uploaded_records(read_upload(WORKBOOK.name, WORKBOOK.read_bytes()), inputs)
        self.assertEqual(len(records), 1042)
        self.assertEqual(set(records[0]), {"label", "values", "sides"})  # no recorded sex is shown
        self.assertEqual(uploaded_records(pd.DataFrame({"Gender": ["M"], "Age": [30]}), inputs), [])
        app = run_page("Estimate", cleaned_data=read_upload(WORKBOOK.name, WORKBOOK.read_bytes()))
        self.assertFalse(app.exception)

    def test_ethnicity_evidence_comes_from_the_result_files(self):
        from craniolab import explorer
        evidence = explorer.payload()["ethnicity"]
        groups = pd.read_csv(RESULTS / explorer.FAIR / "app_group_metrics.csv")
        groups = groups[groups.Model == "Tuned QCNN"].set_index("Ethnicity")
        tests = pd.read_csv(RESULTS / explorer.FAIR / "app_group_tests.csv", index_col="Model")
        self.assertAlmostEqual(evidence["p"], tests.loc["Tuned QCNN", "p value"])
        self.assertEqual(sum(g["records"] for g in evidence["groups"]), 1042)
        for group in evidence["groups"]:
            self.assertAlmostEqual(group["acc"], groups.loc[group["name"], "Accuracy"])
        template = (PROJECT / "craniolab" / "explorer.html").read_text()
        self.assertIn("No significant difference between groups", template)

    def test_pages_send_no_patient_record(self):
        # The app runs online, so the browser gets counts and scores only (notebook 31), never a record.
        self.assertNotIn("X", self.data)
        self.assertNotIn("y", self.data)
        cells = np.array(self.data["grid"]["cells"])
        self.assertEqual(int(cells[:, 2:].sum()), 1042)
        source = (PROJECT / "craniolab" / "explorer.py").read_text()
        self.assertNotIn("load_dataset", source)
        scores = pd.read_csv(RESULTS / "app_summaries" / "group_scores.csv")
        qcnn = next(m for m in self.data["models"] if m["final"])
        for _, row in scores[scores.Model == self.final].iterrows():
            self.assertAlmostEqual(qcnn["eth"][row.Ethnicity]["Macro F1"], row["Macro F1"])

    def test_estimate_page_marks_an_old_result(self):
        template = (PROJECT / "craniolab" / "explorer.html").read_text()
        self.assertIn("Values changed. Click Estimate sex to update the result.", template)

    def test_no_results_typed_into_page_code(self):
        typed = re.compile(r"""["'][^"'{}]*\b\d+(\.\d+)?\s?%[^"'{}]*["']""")
        for path in [PROJECT / "app.py", PROJECT / "craniolab" / "explorer.py",
                     *sorted((PROJECT / "craniolab" / "pages").glob("*.py"))]:
            with self.subTest(file=path.name):
                found = [line.strip() for line in path.read_text().splitlines() if typed.search(line)]
                self.assertEqual(found, [], f"Percentages typed into {path.name}")
        template = (PROJECT / "craniolab" / "explorer.html").read_text()
        self.assertEqual(re.findall(r"\b\d{2}\.\d%", template), [], "Percentages typed into explorer.html")


if __name__ == "__main__":
    unittest.main()
