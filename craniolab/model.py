"""Load the final QCNN saved by notebook 27 and use it to estimate sex from four measurements."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from pennylane import numpy as pnp

from qcnn_experiments import build_model

MODEL_FOLDER = Path(__file__).resolve().parent.parent / "results" / "final_qcnn"
# The two orbital inputs are averages of the right and left orbit, so the app names them that way.
AVERAGES = {"Ec-Dc Orbital Width": "Average orbital width", "UMo-Lmo Orbital Height": "Average orbital height"}


@dataclass
class Prediction:
    label: str                 # "Female" or "Male"
    probability_male: float    # model output between 0 and 1
    influence: dict            # measurement -> change in probability it caused (+ towards male)
    outside_range: list        # measurements outside the range seen in training


class FinalQCNN:
    def __init__(self, folder=MODEL_FOLDER):
        folder = Path(folder)
        self.settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        self.inputs = {**self.settings["inputs"], **AVERAGES}  # column name -> label shown
        self.threshold = self.settings["threshold"]
        self.scaler = joblib.load(folder / "scaler.joblib")
        self.weights = pnp.array(np.load(folder / "weights.npy"), requires_grad=False)
        self._predict, _, _ = build_model(self.settings["config"])
        self.low = np.array([self.settings["training_range"][name][0] for name in self.inputs])
        self.high = np.array([self.settings["training_range"][name][1] for name in self.inputs])

    def probability(self, scaled_rows):
        return np.asarray(self._predict(self.weights, pnp.array(scaled_rows, requires_grad=False)), dtype=float)

    def predict(self, values):
        """values: measurement column name -> millimetres."""
        measured = np.array([float(values[name]) for name in self.inputs])
        if not np.isfinite(measured).all() or (measured <= 0).any():
            raise ValueError("Enter a positive number for each measurement.")

        scaled = self.scaler.transform(measured.reshape(1, -1))
        # Replace one measurement at a time with the training average (0 after scaling)
        # to see how far that measurement moved the result.
        without_each = np.repeat(scaled, len(self.inputs), axis=0)
        np.fill_diagonal(without_each, 0.0)
        probabilities = self.probability(np.vstack([scaled, without_each]))
        probability = probabilities[0]

        return Prediction(
            label="Male" if probability >= self.threshold else "Female",
            probability_male=float(probability),
            influence={name: float(probability - other) for name, other in zip(self.inputs, probabilities[1:])},
            outside_range=[name for name, value, low, high in zip(self.inputs, measured, self.low, self.high)
                           if value < low or value > high],
        )
