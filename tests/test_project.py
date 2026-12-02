
from pathlib import Path
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = BASE_DIR / "data" / "mental_tiredness_score_prediction_dataset.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
METRICS_PATH = BASE_DIR / "reports" / "metrics.json"


def test_dataset_exists():
    assert DATA_PATH.exists(), "Dataset file not found"


def test_dataset_can_be_loaded():
    df = pd.read_csv(DATA_PATH)
    assert not df.empty, "Dataset is empty"


def test_model_exists():
    assert MODEL_PATH.exists(), "Model file not found"


def test_model_can_be_loaded():
    model = joblib.load(MODEL_PATH)
    assert model is not None


def test_metrics_exists():
    assert METRICS_PATH.exists(), "Metrics file not found"
