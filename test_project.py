
import pandas as pd

from sklearn.model_selection import train_test_split

from pipeline import (
    load_data,
    preprocess_data,
    train_models,
    evaluate_models
)


def test_data_loading():

    data = load_data()

    assert data.shape == (650, 8)
    assert "attrition" in data.columns


def test_preprocessing():

    data = load_data()

    X, y, preprocessor = preprocess_data(data)

    assert len(X) == len(y)
    assert y.isna().sum() == 0


def test_model_training():

    data = load_data()

    X, y, preprocessor = preprocess_data(data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    trained = train_models(
        X_train, y_train, preprocessor
    )

    assert len(trained) == 2


def test_model_evaluation():

    data = load_data()

    X, y, preprocessor = preprocess_data(data)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    trained = train_models(
        X_train, y_train, preprocessor
    )

    results = evaluate_models(
        trained, X_test, y_test
    )

    assert len(results) == 2
    assert results["Accuracy"].between(0, 1).all()
    assert results["F1 Score"].max() > 0
