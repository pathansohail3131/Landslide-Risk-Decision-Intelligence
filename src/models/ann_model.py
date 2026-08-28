from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split

from src.config import load_config
from src.models.base import ModelPipeline, smote_enn_resample
from src.preprocessing.pipeline import FEATURE_COLS, build_scale_onehot_preprocessor

_cfg = load_config()["models"]["ann"]


def _build_keras_model(input_dim: int, hidden_units, dropout, learning_rate, seed) -> tf.keras.Model:
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units, activation="relu"))
        model.add(tf.keras.layers.Dropout(dropout))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model


class ANNPipeline(ModelPipeline):
    """Early-stopping validation split is carved from the REAL (pre-SMOTEENN)
    fold-training data, not from synthetic SMOTE-ENN samples — validation
    loss during training should reflect the true data distribution.
    """

    name = "ann"

    def __init__(self, **overrides):
        self.params = {**_cfg, **overrides}
        self.preprocessor_ = None
        self.model_: tf.keras.Model | None = None

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "ANNPipeline":
        seed = self.params["random_state"]
        Xtr_raw, Xval_raw, ytr_raw, yval_raw = train_test_split(
            X[FEATURE_COLS], y, test_size=0.15, stratify=y, random_state=seed
        )

        self.preprocessor_ = build_scale_onehot_preprocessor()
        Xtr_t = self.preprocessor_.fit_transform(Xtr_raw)
        Xval_t = self.preprocessor_.transform(Xval_raw)

        Xtr_res, ytr_res = smote_enn_resample(Xtr_t, ytr_raw)

        self.model_ = _build_keras_model(
            input_dim=Xtr_res.shape[1],
            hidden_units=self.params["hidden_units"],
            dropout=self.params["dropout"],
            learning_rate=self.params["learning_rate"],
            seed=seed,
        )
        early_stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.params["early_stopping_patience"], restore_best_weights=True
        )
        self.model_.fit(
            Xtr_res, ytr_res,
            validation_data=(Xval_t, yval_raw),
            epochs=self.params["epochs"],
            batch_size=self.params["batch_size"],
            callbacks=[early_stop],
            verbose=0,
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        Xt = self.preprocessor_.transform(X[FEATURE_COLS])
        return self.model_.predict(Xt, verbose=0).ravel()

    def save(self, dir_path: Path) -> None:
        dir_path.mkdir(parents=True, exist_ok=True)
        self.model_.save(dir_path / "ann_final_model.keras")
        joblib.dump(self.preprocessor_, dir_path / "ann_preprocessor.pkl")

    @classmethod
    def load(cls, dir_path: Path) -> "ANNPipeline":
        obj = cls()
        obj.model_ = tf.keras.models.load_model(dir_path / "ann_final_model.keras")
        obj.preprocessor_ = joblib.load(dir_path / "ann_preprocessor.pkl")
        return obj
