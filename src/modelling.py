import mlflow.sklearn
import pandas as pd
import mlflow
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_and_log_model(data_path: str, tracking_uri: str = "http://127.0.0.1:5000/") -> None:
    """
    Melatih model dan menyimpannya ke MLflow.

    Args:
        data_path: Path ke file CSV yang berisi dataset (harus memiliki kolom 'Credit_Score').
        tracking_uri: MLflow tracking server URI.
    """
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("Latihan Credit Scoring")

    data = pd.read_csv(data_path)

    if "Credit_Score" not in data.columns:
        raise ValueError("Dataset harus memiliki kolom 'Credit_Score'.")
    
    X = data.drop("Credit_Score", axis=1)
    y = data["Credit_Score"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    params = {"n_estimators": 100, "max_depth": 10, "random_state": 42}
    model = RandomForestClassifier(**params)

    with mlflow.start_run() as run:
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)

        mlflow.log_params(params)
        mlflow.log_metric("accuracy", float(acc))

        input_example = X_test.head(5)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example
        )

        print("Model berhasil dilatih dan dilog ke MLflow.")
        print(f"run_id: {run.info.run_id}")
        print(f"accuracy: {acc:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train RandomForest and log to MLflow")
    parser.add_argument("--data", required=True, help="Path to train CSV (must contain Credit_Score column)")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000/", help="MLflow tracking URI")
    args = parser.parse_args()

    train_and_log_model(args.data, args.tracking_uri)