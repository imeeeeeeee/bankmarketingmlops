"""Constantes et utilitaires partagés par tous les scripts du projet."""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA = ROOT / "data" / "raw" / "bank_marketing.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
X_TRAIN = PROCESSED_DIR / "X_train.csv"
X_TEST = PROCESSED_DIR / "X_test.csv"
Y_TRAIN = PROCESSED_DIR / "y_train.csv"
Y_TEST = PROCESSED_DIR / "y_test.csv"
METRICS_DIR = ROOT / "metrics"
MODELS_DIR = ROOT / "models"
PRODUCTION_MODEL_DIR = MODELS_DIR / "production_model"
REPORTS_DIR = ROOT / "reports"

TARGET = "y"

# Selon la version d'OpenML, les colonnes peuvent s'appeler V1..V16 -> on les renomme
OPENML_COLUMNS = {
    "V1": "age", "V2": "job", "V3": "marital", "V4": "education",
    "V5": "default", "V6": "balance", "V7": "housing", "V8": "loan",
    "V9": "contact", "V10": "day", "V11": "month", "V12": "duration",
    "V13": "campaign", "V14": "pdays", "V15": "previous", "V16": "poutcome",
}

NUMERIC_FEATURES = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL_FEATURES = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "poutcome",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def tracking_uri() -> str:
    """URI MLflow : variable d'env MLFLOW_TRACKING_URI si définie, sinon ./mlruns."""
    return os.getenv("MLFLOW_TRACKING_URI", (ROOT / "mlruns").as_uri())
