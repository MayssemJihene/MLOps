"""Exemple de test unitaire (a adapter a votre projet)."""

import os

from model_pipeline import load_model, prepare_data, save_model, train_model

DATA_FILE = "Churn_Modelling.csv"


def test_prepare_data_shapes():
    X_train, X_test, y_train, y_test = prepare_data(DATA_FILE)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_train) > 0


def test_save_and_load_model(tmp_path):
    X_train, _, y_train, _ = prepare_data(DATA_FILE)
    model = train_model(X_train, y_train)
    path = os.path.join(tmp_path, "model.joblib")
    save_model(model, path)
    assert os.path.exists(path)
    assert load_model(path) is not None
