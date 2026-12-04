import json
import os
from pathlib import Path
from dotenv import load_dotenv
from prefect import flow, task
import urllib
from src.ingest import clean_retail_data
from src.evaluate import validate_data
from src.features import create_features
from src.train import train_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

@task(name="clean_retail_data", retries=1, retry_delay_seconds=5)
def clean_retail_data_task(raw_path: str = "data/raw/online_retail.csv", out_path: str = "data/processed/cleaned_retail.csv") -> str:
    raw = Path(raw_path)
    if not raw.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw}")

    return clean_retail_data(raw_path=raw_path, out_path=out_path)


@task(name="validate_with_deepchecks", retries=1, retry_delay_seconds=5)
def validate_with_deepchecks_task(dataset_path: str) -> str:
    data_file = Path(dataset_path)
    if not data_file.exists():
        raise FileNotFoundError(f"Processed dataset not found: {data_file}")

    return validate_data(dataset_path) 


def build_features_task(validated_csv, feature_script_path: str = "src/features.py") -> dict[str, str]:
    script = Path(feature_script_path)
    if not script.exists():
        raise FileNotFoundError(f"Feature engineering script not found: {script}")

    script = Path(validated_csv)
    if not script.exists():
        raise FileNotFoundError(f"validation of deepcheck failed: {script}")

    return create_features()


@task(name="train_models", retries=1, retry_delay_seconds=5)
def train_models_task(features_path, train_script_path: str = "src/train.py"):
    script = Path(train_script_path)
    if not script.exists():
        raise FileNotFoundError(f"Training script not found: {script}")

    return train_models(features_path)


@task
def send_alert(title: str, message: str) -> None:
    webhook_url = os.getenv("PREFECT_ALERT_WEBHOOK_URL")
    if not webhook_url:
        return

    payload = json.dumps({"content": f"**{title}**\n{message}"}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "RetailPulsePrefectBot/1.0 (+https://example.local)",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10):
        pass


@flow(name="prefect_ml_pipeline", log_prints=True)
def prefect_ml_pipeline():
    cleaned_csv = clean_retail_data_task()
    validated_csv = validate_with_deepchecks_task(cleaned_csv)
    features_path = build_features_task(validated_csv)
    is_success, time = train_models_task(features_path)
    status = "Succeeded" if is_success else "Failed"
    send_alert("Prefect Pipeline status", f"Pipeline {status} at {time}")


if __name__ == "__main__":
    prefect_ml_pipeline()