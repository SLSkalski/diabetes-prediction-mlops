import os
import sys
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from pathlib import Path
import requests

DATA_URL = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "random_forest.joblib"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "BMI",
    "Age",
]
TARGET = "Outcome"


def download_dataset(csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset to {csv_path} ...")
    r = requests.get(DATA_URL, timeout=30)
    r.raise_for_status()
    csv_path.write_text(r.text, encoding="utf-8")
    print("Dataset downloaded.")


def load_data() -> pd.DataFrame:
    csv_path = DATA_DIR / "diabetes.csv"
    if not csv_path.exists():
        download_dataset(csv_path)
    df = pd.read_csv(csv_path)
    # Basic cleaning: fill possible NaNs in selected features
    df = df.copy()
    for col in FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


def train_and_save_model(random_state: int = 42, n_estimators: int = 200, max_depth: int | None = None) -> None:
    df = load_data()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "features": FEATURES}, MODEL_PATH)
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    # Allow param overrides from CLI if desired
    rs = int(os.getenv("RANDOM_STATE", "42"))
    n_est = int(os.getenv("N_ESTIMATORS", "200"))
    max_d_env = os.getenv("MAX_DEPTH")
    max_d = int(max_d_env) if (max_d_env and max_d_env.isdigit()) else None
    train_and_save_model(random_state=rs, n_estimators=n_est, max_depth=max_d)
