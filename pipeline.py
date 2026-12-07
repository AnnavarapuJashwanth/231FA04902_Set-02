
import os
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

from prefect import task, flow

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

DATA_PATH = "set2_employee_attrition.csv"

NUMERIC = [
    "age",
    "monthly_salary",
    "years_at_company",
    "job_satisfaction",
    "commute_distance_km"
]

CATEGORICAL = ["overtime", "department"]


# ==================================
# TASK 1: DATA LOADING
# ==================================

@task(name="Data Loading")
def load_data(path=DATA_PATH):

    data = pd.read_csv(path)

    required = NUMERIC + CATEGORICAL + ["attrition"]

    if not set(required).issubset(data.columns):
        raise ValueError(
            f"Missing columns: {set(required) - set(data.columns)}"
        )

    print("Data loaded:", data.shape)

    return data


# ==================================
# TASK 2: DATA PREPROCESSING
# ==================================

@task(name="Data Preprocessing")
def preprocess_data(data):

    X = data.drop("attrition", axis=1)

    y = data["attrition"].astype(str).str.strip().str.lower().map({
        "no": 0,
        "yes": 1
    })

    if y.isna().any():
        raise ValueError("Invalid target values")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline, CATEGORICAL)
    ])

    print("Data preprocessing completed!")

    return X, y, preprocessor


# ==================================
# TASK 3: MODEL TRAINING
# ==================================

@task(name="Model Training")
def train_models(X_train, y_train, preprocessor):

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced"
        )
    }

    trained = {}

    for name, algorithm in models.items():

        model_pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", algorithm)
        ])

        model_pipeline.fit(X_train, y_train)

        trained[name] = model_pipeline

        print(name, "trained successfully")

    return trained


# ==================================
# TASK 4: MODEL EVALUATION
# ==================================

@task(name="Model Evaluation")
def evaluate_models(trained, X_test, y_test):

    results = []

    os.makedirs("models", exist_ok=True)

    for name, model in trained.items():

        predictions = model.predict(X_test)

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            )
        }

        results.append(metrics)

        print("\n", name)
        print(metrics)

        cm = confusion_matrix(y_test, predictions)

        print("Confusion Matrix:")
        print(cm)

        # MLflow experiment tracking

        with mlflow.start_run(run_name=name):

            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)
            mlflow.log_param("class_weight", "balanced")

            mlflow.log_metrics({
                "accuracy": metrics["Accuracy"],
                "precision": metrics["Precision"],
                "recall": metrics["Recall"],
                "f1_score": metrics["F1 Score"]
            })

            mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                serialization_format="pickle"
            )

    return pd.DataFrame(results)


# ==================================
# MAIN ORCHESTRATION PIPELINE
# ==================================

@flow(name="Employee Attrition MLOps Pipeline")
def run_pipeline():

    print("\nStarting Employee Attrition Pipeline")

    # Configure MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    mlflow.set_experiment("Employee_Attrition_Prediction")

    # Step 1: Load data
    data = load_data()

    # Step 2: Preprocess data
    X, y, preprocessor = preprocess_data(data)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Step 3: Train models
    trained = train_models(
        X_train, y_train, preprocessor
    )

    # Step 4: Evaluate models
    results = evaluate_models(
        trained, X_test, y_test
    )

    # Save evaluation results
    results.to_csv(
        "models/evaluation_results.csv",
        index=False
    )

    # Select best model using F1-score
    best_name = results.sort_values(
        "F1 Score", ascending=False
    ).iloc[0]["Model"]

    best_model = trained[best_name]

    # Save best model
    joblib.dump(
        best_model,
        "models/best_model.joblib"
    )

    print("\nMODEL COMPARISON")
    print(results)

    print("\nBest Model:", best_name)

    print("Best model saved successfully!")

    print("\nEmployee Attrition Pipeline Completed!")

    return results


# ==================================
# EXECUTE PIPELINE
# ==================================

if __name__ == "__main__":
    run_pipeline()
