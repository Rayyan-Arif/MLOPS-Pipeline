from pathlib import Path
import runpy
from prefect import flow, task
from src.ingest import clean_retail_data
from src.evaluate import validate_data
from src.features import create_features
from src.train import train_models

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

    train_models(features_path)


@flow(name="prefect_ml_pipeline", log_prints=True)
def prefect_ml_pipeline() -> dict[str, str]:
    cleaned_csv = clean_retail_data_task()
    validated_csv = validate_with_deepchecks_task(cleaned_csv)
    features_path = build_features_task(validated_csv)
    train_models_task(features_path)
    print("Pipeline finished!")


if __name__ == "__main__":
    prefect_ml_pipeline()