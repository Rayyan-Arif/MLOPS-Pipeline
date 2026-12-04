import numpy as np
np.Inf = np.inf

from pathlib import Path

import joblib
import pandas as pd
import pytest
from deepchecks.tabular import Dataset
from deepchecks.tabular.suites import data_integrity, train_test_validation
from fastapi.testclient import TestClient

from api.api import app
from src.helper import load_latest_model


cleaned_retail_data_path = Path("data/processed/cleaned_retail.csv")
timeseries_features_path = Path("data/processed/features_timeseries.csv")
timeseries_model_path = Path("models/timeseries_model.joblib")
evaluation_metrics_path = Path("reports/final_model_metrics.csv")

time_series_features_columns = ["day_of_week", "month", "lag_1d", "lag_7d"]

categorical_features = ["Customer ID", "Country", "Is Cancelled"]
time_series_categorical_features = ["day_of_week"]


def test_data_integrity():
    if not cleaned_retail_data_path.exists():
        pytest.fail(f"Cleaned dataset not found at {cleaned_retail_data_path}")

    cleaned_dataframe = pd.read_csv(cleaned_retail_data_path)
    retail_dataset = Dataset(cleaned_dataframe.drop(columns=["StockCode", "Invoice", "Description"], errors="ignore"), cat_features=categorical_features)

    suite = data_integrity()
    suite.remove(5)

    integrity_suite_result = suite.run(retail_dataset)

    assert integrity_suite_result.passed(), (
        f"Data integrity checks failed:\n{integrity_suite_result}"
    )


def test_timeseries_train_test_drift_and_validation():
    if not timeseries_features_path.exists():
        pytest.fail(f"Time-series features not found at {timeseries_features_path}")

    timeseries_dataframe = pd.read_csv(timeseries_features_path)

    split_index = int(len(timeseries_dataframe) * 0.8)

    training_dataframe = timeseries_dataframe.iloc[:split_index]

    testing_dataframe = timeseries_dataframe.iloc[split_index:]

    target_column = "daily_revenue"

    training_dataset = Dataset(
        training_dataframe,
        label=target_column,
        features=time_series_features_columns,
        cat_features=time_series_categorical_features
    )
    testing_dataset = Dataset(
        testing_dataframe,
        label=target_column,
        features=time_series_features_columns,
        cat_features=time_series_categorical_features
    )

    trained_timeseries_model = load_latest_model("timeseries_model")

    suite = train_test_validation()

    suite.remove(9)
    suite.remove(10)
    suite.remove(11)

    validation_result = suite.run(
        train_dataset=training_dataset,
        test_dataset=testing_dataset,
        model=trained_timeseries_model,
    )

    print(validation_result.get_not_passed_checks())

    assert validation_result.passed(), (
        f"Train-test drift or model validation failed:\n{validation_result}"
    )


def test_saved_model_performance_metrics():
    if not evaluation_metrics_path.exists():
        pytest.fail(f"Metrics report not found at {evaluation_metrics_path}")

    metrics_dataframe = pd.read_csv(evaluation_metrics_path)
    assert not metrics_dataframe.empty, "Evaluation metrics report is empty."

    for metric_column in ("f1_score", "r2", "accuracy"):
        if metric_column in metrics_dataframe.columns:
            minimum_score = metrics_dataframe[metric_column].min()
            assert minimum_score >= 0.0, (
                f"Metric '{metric_column}' fell below minimum threshold: {minimum_score}"
            )


def test_fastapi():
    with TestClient(app) as api_client:
        health_response = api_client.get("/health")
        assert health_response.status_code == 200

        sample_request_payload = {
            "day_of_week": 2,
            "month": 11,
            "lag_1d": 15200.5,
            "lag_7d": 14800.0,
        }
        prediction_response = api_client.post(
            "/predict/timeseries",
            json=sample_request_payload,
        )

        assert prediction_response.status_code == 200
        response_payload = prediction_response.json()
        assert "predicted_daily_revenue" in response_payload