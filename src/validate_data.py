
import pandas as pd
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR
    / "data"
    / "mental_tiredness_score_prediction_dataset.csv"
)

REPORT_PATH = BASE_DIR / "reports" / "data_validation.json"

TARGET = "mental_tiredness_score"


def validate_data():

    df = pd.read_csv(DATA_PATH)

    assert not df.empty, "Dataset is empty"

    assert TARGET in df.columns, "Target column missing"

    assert df.shape[1] == 18, "Unexpected column count"

    assert df[TARGET].notna().all(), "Missing target values"

    assert pd.api.types.is_numeric_dtype(
        df[TARGET]
    ), "Target must be numeric"

    report = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "target": TARGET,
        "status": "passed"
    }

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(REPORT_PATH, "w") as file:
        json.dump(report, file, indent=4)

    print("Dataset validation successful!")
    print(report)


if __name__ == "__main__":
    validate_data()
