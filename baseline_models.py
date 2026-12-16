"""The classical comparison models (settings fixed in notebook 03), shared by notebooks 17, 28, 30 and 31.

The keyword settings default to the notebook 03 values; notebook 31 passes others when tuning.

Each fit_predict function trains on the training rows and returns the probability of male for the
test rows, plus a few details about the fitted model."""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
CNN_SETTINGS = {"max_epochs": 150, "patience": 15, "batch_size": 32}


def fit_predict_logistic(X, y, groups, train_rows, test_rows, C=1.0):
    model = Pipeline([("scaler", StandardScaler()),
                      ("logistic", LogisticRegression(solver="lbfgs", C=C, max_iter=1000))])
    model.fit(X[train_rows], y[train_rows])
    return model.predict_proba(X[test_rows])[:, 1], {"Parameters": X.shape[1] + 1}


def fit_predict_mlp(X, y, groups, train_rows, test_rows, hidden=(64, 32), alpha=0.0001):
    model = Pipeline([("scaler", StandardScaler()),
                      ("mlp", MLPClassifier(hidden_layer_sizes=hidden, activation="relu", alpha=alpha,
                                            max_iter=1000, random_state=SEED))])
    model.fit(X[train_rows], y[train_rows])
    mlp = model["mlp"]
    parameters = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)
    return model.predict_proba(X[test_rows])[:, 1], {"Parameters": parameters, "Steps": mlp.n_iter_}


def fit_predict_xgboost(X, y, groups, train_rows, test_rows, n_estimators=100, max_depth=3, learning_rate=0.1):
    model = XGBClassifier(objective="binary:logistic", eval_metric="logloss", n_estimators=n_estimators,
                          max_depth=max_depth, learning_rate=learning_rate, subsample=1.0, colsample_bytree=1.0,
                          tree_method="hist", random_state=SEED, n_jobs=1)
    model.fit(X[train_rows], y[train_rows])
    nodes = sum(tree.count("\n") for tree in model.get_booster().get_dump())
    return model.predict_proba(X[test_rows])[:, 1], {"Parameters": nodes, "Steps": n_estimators}


def build_cnn(n_inputs, filters=16, dense=16):
    import tensorflow as tf
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_inputs, 1)),
        tf.keras.layers.Conv1D(filters, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling1D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(dense, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="binary_crossentropy")
    return model


def fit_predict_cnn(X, y, groups, train_rows, test_rows, filters=16, dense=16):
    """Choose the epoch count on a grouped 20% of the training rows, then refit on all training rows."""
    import tensorflow as tf
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit_part, val_part = next(splitter.split(train_rows, y[train_rows], groups[train_rows]))
    fit_rows, val_rows = train_rows[fit_part], train_rows[val_part]
    assert not set(groups[fit_rows]) & set(groups[val_rows])

    def as_inputs(scaler, rows):
        return scaler.transform(X[rows]).astype("float32")[..., None]

    scaler = StandardScaler().fit(X[fit_rows])
    stopping = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=CNN_SETTINGS["patience"],
                                                restore_best_weights=True)
    history = build_cnn(X.shape[1], filters, dense).fit(
        as_inputs(scaler, fit_rows), y[fit_rows].astype("float32"),
        validation_data=(as_inputs(scaler, val_rows), y[val_rows].astype("float32")),
        epochs=CNN_SETTINGS["max_epochs"], batch_size=CNN_SETTINGS["batch_size"], callbacks=[stopping], verbose=0)
    epochs = int(np.argmin(history.history["val_loss"]) + 1)

    scaler = StandardScaler().fit(X[train_rows])
    model = build_cnn(X.shape[1], filters, dense)
    model.fit(as_inputs(scaler, train_rows), y[train_rows].astype("float32"),
              epochs=epochs, batch_size=CNN_SETTINGS["batch_size"], verbose=0)
    probability = model.predict(as_inputs(scaler, test_rows), verbose=0).ravel()
    return probability, {"Parameters": model.count_params(), "Steps": epochs}


MODELS = {"CNN": fit_predict_cnn, "XGBoost": fit_predict_xgboost, "MLP": fit_predict_mlp}
