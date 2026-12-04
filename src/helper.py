from pathlib import Path

import joblib


def load_latest_model(model_prefix: str):
    models_dir = Path("models")
    files = list(models_dir.glob(f"{model_prefix}_*.joblib"))

    if not files:
        raise FileNotFoundError(f"No models found for '{model_prefix}' in '{models_dir}'")

    latest_file = max(files, key=lambda p: p.stat().st_mtime)
    return joblib.load(latest_file)