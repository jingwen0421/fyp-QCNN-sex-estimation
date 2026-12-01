"""Checks that CranioLab shows the saved results, and nothing typed into the code.

Run from the project folder:  python -m unittest discover tests
"""

import re
import sys
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT / "results"
sys.path.insert(0, str(PROJECT))


def run_page(name, **state):
    app = AppTest.from_file(str(PROJECT / "app.py"), default_timeout=120)
    app.session_state["page"] = name
    for key, value in state.items():
        app.session_state[key] = value
    app.run()
    return app


def page_text(app):
    return " ".join(str(item.value) for kind in (app.markdown, app.caption) for item in kind)


class SavedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary = pd.read_csv(RESULTS / "final_comparison" / "summary.csv", index_col="Model")
        cls.info = pd.read_csv(RESULTS / "final_comparison" / "model_info.csv", index_col="Model")
        cls.final = "Tuned QCNN"

    def test_every_page_renders(self):
        for name in ("Overview", "Dataset", "Sex estimation", "Evaluation"):
            with self.subTest(page=name):
                app = run_page(name)
                self.assertFalse(app.exception, f"{name} raised {app.exception}")

    def test_overview_shows_final_qcnn_and_classical_models(self):
        text = page_text(run_page("Overview"))
        for model, row in self.info.iterrows():
            shown = row["Type"] == "Classical" or row["Final model"]
            self.assertEqual(row["Display name"] in text, bool(shown), model)
            if shown:
                self.assertIn(f"{self.summary.loc[model, 'Accuracy']:.1%}", text, model)

    def test_evaluation_sentence_uses_saved_numbers(self):
        text = page_text(run_page("Evaluation"))
        final = self.summary.loc[self.final]
        self.assertIn(f"{final['Accuracy']:.1%}</b> with {int(self.info.loc[self.final, 'Parameters'])} parameters", text)
        tests = pd.read_csv(RESULTS / "final_comparison" / "group_tests.csv", index_col="Model")
        self.assertIn(f"p = {tests.loc[self.final, 'p value']:.2f}", text)

    def test_timeline_scores_come_from_summaries(self):
        from craniolab import results
        scores = {step.name: step.score for step in results.timeline() if step.score}
        early = pd.read_csv(RESULTS / "baseline_cross_validation" / "summary.csv", header=[0, 1], index_col=0)
        self.assertEqual(scores["Initial QCNN"], f"{early.loc['Initial QCNN', ('Accuracy', 'mean')]:.1%}")
        self.assertEqual(scores["Improved QCNN"], f"{early.loc['Improved QCNN', ('Accuracy', 'mean')]:.1%}")
        self.assertEqual(scores["Final QCNN confirmed"], f"{self.summary.loc[self.final, 'Accuracy']:.1%}")

    def test_estimate_matches_saved_model(self):
        from craniolab.model import FinalQCNN
        model = FinalQCNN()
        ranges = pd.read_csv(RESULTS / "final_qcnn" / "input_summary.csv", index_col="Measurement")
        values = {name: round(float(ranges.loc[name, "Male average"]), 2) for name in model.inputs}

        app = run_page("Sex estimation", **{f"input_{i}": v for i, v in enumerate(values.values())})
        next(b for b in app.button if b.label == "Estimate sex").click().run()
        self.assertFalse(app.exception)
        expected = model.predict(values)
        text = page_text(app)
        self.assertIn(expected.label, text)
        self.assertIn(f"Model output {expected.probability_male:.2f}", text)
        self.assertIn(f"{self.summary.loc[self.final, 'Accuracy']:.1%}", text)

    def test_uploaded_record_path(self):
        from craniolab.measurements import read_upload
        from dataset import WORKBOOK
        data = read_upload(WORKBOOK.name, WORKBOOK.read_bytes())
        app = run_page("Sex estimation", cleaned_data=data, estimate_source="Pick from uploaded data")
        app.selectbox[0].select(0).run()
        next(b for b in app.button if b.label == "Estimate sex").click().run()
        self.assertFalse(app.exception)
        self.assertIn("Recorded sex:", page_text(app))
        for name in ("Overview", "Dataset"):
            app.session_state["page"] = name
            app.run()
            self.assertFalse(app.exception, name)

    def test_no_results_typed_into_page_code(self):
        typed = re.compile(r"""["'][^"'{}]*\b\d+(\.\d+)?\s?%[^"'{}]*["']""")
        for path in [PROJECT / "app.py", *sorted((PROJECT / "craniolab" / "pages").glob("*.py"))]:
            with self.subTest(file=path.name):
                found = [line.strip() for line in path.read_text().splitlines() if typed.search(line)]
                self.assertEqual(found, [], f"Percentages typed into {path.name}")


if __name__ == "__main__":
    unittest.main()
