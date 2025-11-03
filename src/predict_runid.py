import mlflow
import json
import os
import pandas as pd
from mlflow.models import validate_serving_input


def load_input_example_from_artifact(run_id: str, tracking_uri: str = "http://127.0.0.1:5000/"):
    """
    Mencoba mengambil serving_input_example.json atau input_example dari artifact model.
    Jika tidak ditemukan, mengembalikan None.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.tracking.MlflowClient(tracking_uri)

    model_uri = f"runs:/{run_id}/model"

    artifact_rel_paths = [
        "model/serving_input_example.json",
        "model/input_example.json",
        "serving_input_example.json",
        "input_example.json",
    ]

    for rel in artifact_rel_paths:
        try:
            local_path = client.download_artifacts(run_id, rel)
            if os.path.isdir(local_path):
                continue
            with open(local_path, "r") as f:
                return json.load(f)
        except Exception:
            continue
    return None


def validate_and_predict(run_id: str, payload: dict = None, tracking_uri: str = "http://127.0.0.1:5000/") -> dict:
    """
    Validasi payload terhadap signature model yang tersimpan di MLflow
    lalu memuat model dan melakukan prediksi.

    Args:
        run_id: run_id MLflow yang berisi model
        payload: dict berformat sesuai model (mis. {"dataframe_split": {"columns": [...], "data": [...]}})
        tracking_uri: alamat MLflow Tracking Server

    Returns:
        dict berisi hasil prediksi dan metadata dasar.
    """
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"runs:/{run_id}/model"

    if payload is None:
        example = load_input_example_from_artifact(run_id, tracking_uri)
        if example is None:
            raise ValueError("Payload tidak diberikan dan artefak input_example tidak ditemukan. Berikan payload secara manual.")
        if "dataframe_split" in example:
            payload = example
        elif "inputs" in example:
            payload = {"dataframe_split": example["inputs"]}
        else:
            payload = {"dataframe_split": example}

    if "dataframe_split" not in payload:
        if "inputs" in payload:
            payload = {"dataframe_split": payload["inputs"]}
        else:
            raise ValueError("Payload harus memiliki key 'dataframe_split' atau 'inputs'.")
        
    validate_serving_input(model_uri, payload)

    model = mlflow.pyfunc.load_model(model_uri)

    df = pd.DataFrame(payload["dataframe_split"]["data"], columns=payload["dataframe_split"]["columns"])

    preds = model.predict(df)

    result = {"predictions": preds.tolist() if hasattr(preds, "tolist") else list(preds)}
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Validate and predict MLflow model using run_id")
    parser.add_argument("--run-id", required=True, help="MLflow run_id yang berisi model")
    parser.add_argument("--payload-file", required=False, help="Path ke file JSON payload. Jika tidak diberikan, script akan mencoba mengambilnya dari artifact model.")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5000/", help="MLflow tracking URI")
    args = parser.parse_args()

    payload = None
    if args.payload_file:
        with open(args.payload_file, "r") as f:
            payload = json.load(f)

    out = validate_and_predict(args.run_id, payload, args.tracking_uri)
    print("Hasil prediksi:")
    print(json.dumps(out, indent=4))