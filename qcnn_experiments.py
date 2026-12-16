"""Extended QCNN settings and cached runs for notebooks 18 to 25. Default settings match qcnn_training.REFERENCE.

Input arrays hold the eight measurements; for ethnicity settings a ninth column holds the ethnicity code 0, 1 or 2."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pennylane as qml
from joblib import Parallel, delayed
from pennylane import numpy as pnp
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.preprocessing import MinMaxScaler, StandardScaler

BASE = {
    "inputs": 8,                  # 8, 6 (left and right kept, averages removed) or 4 (averages kept)
    "extra_inputs": 0,            # extra measurements in columns 8 onwards (notebook 30), one more qubit each
    "columns": None,              # explicit input columns, in qubit order (notebook 32); overrides inputs and extra_inputs
    "order": "original",          # "original", "alternate" or "random" + a seed number
    "scaling": "standard", "layers": 2, "learning_rate": 0.01, "batch_size": 32,
    "max_epochs": 100, "patience": 10, "seed": 42,
    "init_range": 0.1,            # circuit weights start in +-init_range
    "start_scale": np.pi / 6,     # starting input weight for standardised inputs
    "weight_decay": 0.0,          # L2 on circuit and readout weights
    "schedule": "fixed",          # "fixed", "cosine" or "plateau"
    "class_weight": False,
    "encoding": "RY",             # "RY", "RX" or "RYRZ"
    "entangler": "CNOT",          # "CNOT", "CZ", "CRZ" or "IsingZZ"
    "connections": "line",        # "line" or "ring"
    "pooling": "CRY",             # "CRY", "CRXCRZ" or "none"
    "shared": True,               # one set of weights per layer
    "readout_wires": "half",      # "half", "all" or "one"
    "ethnicity": "none",          # "none", "group_scaling", "readout_bias", "encoding_offset" or "encoding_weights"
    "reupload": "none",           # "none"; "shared" encodes the inputs again before every layer with the same
                                  # weights; "separate" gives every layer its own input weights and offsets
}
GROUPS = 3  # ethnicity codes 0, 1, 2; code 0 is the reference group for the extra parameters


class GroupScaler:
    """Standardise each measurement within its ethnicity group, using the fitting records only."""

    def fit(self, inputs, codes):
        self.scalers = {code: StandardScaler().fit(inputs[codes == code]) for code in range(GROUPS)}
        return self

    def transform(self, inputs, codes):
        out = np.empty_like(inputs, dtype=float)
        for code, scaler in self.scalers.items():
            rows = codes == code
            if rows.any():
                out[rows] = scaler.transform(inputs[rows])
        return out


def select_inputs(X, config):
    """Columns: width average, R, L, height average, R, L, nasal width, nasal height."""
    columns = {8: list(range(8)), 6: [1, 2, 4, 5, 6, 7], 4: [0, 3, 6, 7]}[config["inputs"]]
    extra = config.get("extra_inputs", 0)
    if (extra or config.get("columns") is not None) and config["ethnicity"] != "none":
        raise ValueError("Extra or explicit inputs are not combined with ethnicity settings.")
    columns = columns + list(range(8, 8 + extra))
    if config.get("columns") is not None:
        columns = list(config["columns"])
    n = len(columns)
    if config["order"] == "alternate":  # spread the nasal pair among the orbital measurements
        nasal, orbital = columns[-2:], columns[:-2]
        half = len(orbital) // 2
        columns = orbital[:half] + [nasal[0]] + orbital[half:] + [nasal[1]]
        columns = columns[:1] + [columns[-1]] + columns[1:-1]
    elif config["order"].startswith("random"):
        columns = [columns[i] for i in np.random.default_rng(int(config["order"][6:])).permutation(n)]
    return X[:, columns]


def build_model(config):
    n = len(config["columns"]) if config.get("columns") is not None else config["inputs"] + config.get("extra_inputs", 0)
    layers = config["layers"]
    pairs = [(i, i + 1) for i in range(0, n - 1, 2)] + [(i, i + 1) for i in range(1, n - 1, 2)]
    if config["connections"] == "ring":
        pairs.append((n - 1, 0))
    trainable_gate = config["entangler"] in ("CRZ", "IsingZZ")
    block = 6 + trainable_gate
    copies = 1 if config["shared"] else len(pairs)
    pool_pairs = [(i, i + 1) for i in range(0, n - 1, 2)]  # with an odd count the last qubit is not pooled
    per_pool = {"CRY": 1, "CRXCRZ": 2, "none": 0}[config["pooling"]]
    stages = [pool_pairs] if per_pool else []
    wires = list(range(1, n, 2)) + ([n - 1] if n % 2 else [])  # an unpooled last qubit is read out directly
    if config["readout_wires"] == "one":
        while len(wires) > 1:
            stages.append([(wires[i], wires[i + 1]) for i in range(0, len(wires) - 1, 2)])
            wires = wires[1::2] + ([wires[-1]] if len(wires) % 2 else [])
    elif config["readout_wires"] == "all":
        wires = list(range(n))
    n_circuit = layers * copies * block + len(stages) * per_pool
    mode = config["ethnicity"]
    n_extra = {"encoding_offset": (GROUPS - 1) * n, "encoding_weights": 2 * (GROUPS - 1) * n,
               "readout_bias": GROUPS - 1}.get(mode, 0)
    reupload = config["reupload"]
    if reupload != "none" and mode in ("encoding_offset", "encoding_weights"):
        raise ValueError("Re-uploading is not combined with ethnicity encoding settings.")
    n_reupload = 2 * n * (layers - 1) if reupload == "separate" else 0
    minmax = config["scaling"] == "minmax"
    start_weight, start_offset = (1.0, 0.0) if minmax else (config["start_scale"], np.pi / 2)

    @qml.qnode(qml.device("default.qubit", wires=n), interface="autograd", diff_method="backprop")
    def circuit(weights, *layer_angles):
        def encode(angles):
            for wire in range(n):
                if config["encoding"] == "RX":
                    qml.RX(angles[..., wire], wires=wire)
                else:
                    qml.RY(angles[..., wire], wires=wire)
                    if config["encoding"] == "RYRZ":
                        qml.RZ(angles[..., wire], wires=wire)

        encode(layer_angles[0])
        position = 0
        for layer in range(layers):
            if layer and reupload != "none":
                encode(layer_angles[layer])
            for index, (first, second) in enumerate(pairs):
                start = position + (0 if config["shared"] else index * block)
                qml.Rot(*weights[start:start + 3], wires=first)
                qml.Rot(*weights[start + 3:start + 6], wires=second)
                if config["entangler"] == "CNOT":
                    qml.CNOT(wires=[first, second])
                elif config["entangler"] == "CZ":
                    qml.CZ(wires=[first, second])
                elif config["entangler"] == "CRZ":
                    qml.CRZ(weights[start + 6], wires=[first, second])
                else:
                    qml.IsingZZ(weights[start + 6], wires=[first, second])
            position += copies * block
        for stage in stages:
            for source, target in stage:
                if config["pooling"] == "CRY":
                    qml.CRY(weights[position], wires=[source, target])
                else:
                    qml.CRX(weights[position], wires=[source, target])
                    qml.CRZ(weights[position + 1], wires=[source, target])
            position += per_pool
        return [qml.expval(qml.PauliZ(wire)) for wire in wires]

    def by_group(indicators, values):  # one row of n values per non-reference group
        return sum(indicators[:, g:g + 1] * values[g * n:(g + 1) * n] for g in range(GROUPS - 1))

    def predict_probability(parameters, inputs):
        # With ethnicity, the last GROUPS - 1 input columns are indicators for codes 1 and 2.
        measurements, indicators = (inputs[:, :n], inputs[:, n:]) if mode in ("encoding_offset", "encoding_weights",
                                                                                "readout_bias") else (inputs, None)
        position = n_circuit
        scale, offset = parameters[position:position + n], parameters[position + n:position + 2 * n]
        position += 2 * n
        if mode == "encoding_offset":
            offset = offset + by_group(indicators, parameters[position:position + n_extra])
        elif mode == "encoding_weights":
            half = n_extra // 2
            scale = scale + by_group(indicators, parameters[position:position + half])
            offset = offset + by_group(indicators, parameters[position + half:position + n_extra])
        angles = [measurements * scale + offset]
        position += 0 if mode == "readout_bias" else n_extra
        if reupload == "shared":
            angles = angles * layers
        elif reupload == "separate":
            for layer in range(layers - 1):
                start = position + 2 * n * layer
                angles.append(measurements * parameters[start:start + n] + parameters[start + n:start + 2 * n])
            position += n_reupload
        expectations = pnp.stack(circuit(parameters[:n_circuit], *angles))
        readout_start = position
        score = (pnp.tensordot(parameters[readout_start:readout_start + len(wires)], expectations, axes=1)
                 + parameters[readout_start + len(wires)])
        if mode == "readout_bias":
            score = score + sum(indicators[:, g] * parameters[len(parameters) - n_extra + g] for g in range(n_extra))
        return 1 / (1 + pnp.exp(-score))

    rng = np.random.default_rng(config["seed"])
    parts = [rng.uniform(-config["init_range"], config["init_range"], n_circuit),
             np.full(n, start_weight), np.full(n, start_offset)]
    decay = [np.ones(n_circuit), np.zeros(2 * n)]
    if mode in ("encoding_offset", "encoding_weights"):  # extra parameters start at zero: same start as no ethnicity
        parts.append(np.zeros(n_extra)), decay.append(np.zeros(n_extra))
    for _ in range(n_reupload // (2 * n)):  # each extra layer starts like the first encoding
        parts += [np.full(n, start_weight), np.full(n, start_offset)]
        decay.append(np.zeros(2 * n))
    parts += [np.full(len(wires), -2.0 / len(wires)), [0.0]]
    decay += [np.ones(len(wires)), [0.0]]
    if mode == "readout_bias":
        parts.append(np.zeros(n_extra)), decay.append(np.zeros(n_extra))
    decayed = np.concatenate(decay)
    return predict_probability, pnp.array(np.concatenate(parts), requires_grad=True), decayed


def train(config, fit_inputs, fit_labels, val_inputs, val_labels, test_inputs=None, return_model=False, history=None):
    """Keep the weights with the lowest validation loss. Returns metrics, validation and test probabilities.

    With return_model=True a fourth value is returned: the best weights and the fitted scaler, for saving.
    Pass a list as history to record the training and validation loss after every epoch (it does not change training)."""
    config = {**BASE, **config}
    started = time.perf_counter()
    mode = config["ethnicity"]
    codes = {name: (None if values is None or mode == "none" else values[:, 8].astype(int))
             for name, values in (("fit", fit_inputs), ("val", val_inputs), ("test", test_inputs))}
    if mode != "none" and config["scaling"] != "standard":
        raise ValueError("Ethnicity settings use standard scaling.")
    fit_inputs, val_inputs = select_inputs(fit_inputs, config), select_inputs(val_inputs, config)
    if mode == "group_scaling":
        scaler = GroupScaler().fit(fit_inputs, codes["fit"])
    else:
        scaler = (MinMaxScaler(feature_range=(0, np.pi), clip=True) if config["scaling"] == "minmax"
                  else StandardScaler()).fit(fit_inputs)

    def prepare(inputs, name):
        if mode == "group_scaling":
            return scaler.transform(inputs, codes[name])
        scaled = scaler.transform(inputs)
        if mode == "none":
            return scaled
        return np.hstack([scaled, np.eye(GROUPS)[codes[name]][:, 1:]])

    fixed = lambda values: pnp.array(values, requires_grad=False)
    fit_x, val_x = fixed(prepare(fit_inputs, "fit")), fixed(prepare(val_inputs, "val"))
    fit_y, val_y = fixed(fit_labels), fixed(val_labels)
    predict_probability, weights, decayed = build_model(config)
    balance = len(fit_labels) / (2 * np.bincount(fit_labels)) if config["class_weight"] else np.ones(2)
    decayed = fixed(decayed)

    def loss(parameters, inputs, labels, weighted=False):
        p = pnp.clip(predict_probability(parameters, inputs), 1e-7, 1 - 1e-7)
        female, male = balance if weighted else (1.0, 1.0)
        value = -pnp.mean(male * labels * pnp.log(p) + female * (1 - labels) * pnp.log(1 - p))
        if weighted and config["weight_decay"]:
            value = value + config["weight_decay"] * pnp.sum(decayed * parameters ** 2)
        return value

    optimiser = qml.AdamOptimizer(stepsize=config["learning_rate"])
    rng = np.random.default_rng(config["seed"])
    best_loss, best_weights, best_epoch, waiting = np.inf, None, 0, 0
    for epoch in range(1, config["max_epochs"] + 1):
        if config["schedule"] == "cosine":
            optimiser.stepsize = config["learning_rate"] * 0.5 * (1 + np.cos(np.pi * (epoch - 1) / config["max_epochs"]))
        elif config["schedule"] == "plateau" and waiting and waiting % 4 == 0:
            optimiser.stepsize /= 2
        order = rng.permutation(len(fit_x))
        for start in range(0, len(order), config["batch_size"]):
            batch = order[start:start + config["batch_size"]]
            weights = optimiser.step(lambda w: loss(w, fit_x[batch], fit_y[batch], True), weights)
        val_loss = float(loss(weights, val_x, val_y))
        if not np.isfinite(val_loss):
            raise FloatingPointError("Validation loss is not finite.")
        if history is not None:
            history.append({"Epoch": epoch, "Training loss": float(loss(weights, fit_x, fit_y)), "Validation loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_weights, best_epoch, waiting = val_loss, np.asarray(weights).copy(), epoch, 0
        else:
            waiting += 1
        if waiting >= config["patience"]:
            break

    frozen = fixed(best_weights)
    val_p = np.asarray(predict_probability(frozen, val_x), dtype=float)
    predicted = (val_p >= 0.5).astype(int)
    result = {"Parameters": len(best_weights), "Best epoch": best_epoch, "Epochs run": epoch,
              "Validation loss": best_loss,
              "Macro F1": f1_score(val_labels, predicted, average="macro"),
              "Accuracy": accuracy_score(val_labels, predicted),
              "Female recall": recall_score(val_labels, predicted, pos_label=0),
              "Male recall": recall_score(val_labels, predicted, pos_label=1),
              "Seconds": time.perf_counter() - started}
    test_p = None
    if test_inputs is not None:
        test_x = fixed(prepare(select_inputs(test_inputs, config), "test"))
        test_p = np.asarray(predict_probability(frozen, test_x), dtype=float)
    if return_model:
        return result, val_p, test_p, {"weights": best_weights, "scaler": scaler, "config": config}
    return result, val_p, test_p


def key_of(change):
    full = {**BASE, **change}
    return json.dumps({k: full[k] for k in sorted(full) if k != "seed" and full[k] != BASE[k]}, sort_keys=True)


def _job(change, fold, seed, X, y, split):
    fit_rows, val_rows = split
    result, val_p, _ = train({**change, "seed": seed}, X[fit_rows], y[fit_rows], X[val_rows], y[val_rows])
    return {"Config": key_of(change), "Fold": fold, "Seed": seed, **result,
            "Validation probabilities": json.dumps([round(float(v), 6) for v in val_p])}


def run_configs(changes, seeds, X, y, splits, cache, n_jobs=8):
    """Run missing config x fold x seed combinations. Every finished run is saved, so reruns resume."""
    cache = Path(cache)
    rows = pd.read_csv(cache).to_dict("records") if cache.is_file() else []
    done = {(r["Config"], r["Fold"], r["Seed"]) for r in rows}
    jobs = []
    for change in changes:
        for seed in seeds:
            for fold in range(len(splits)):
                item = (key_of(change), fold, seed)
                if item not in done:
                    done.add(item)
                    jobs.append((change, fold, seed))
    for row in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
            delayed(_job)(c, f, s, X, y, splits[f]) for c, f, s in jobs):
        rows.append(row)
        pd.DataFrame(rows).to_csv(cache, index=False)
    return pd.DataFrame(rows)
