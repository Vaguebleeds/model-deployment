"""
train_model.py

Trains the final Random Forest model using the best hyperparameters found via
RandomizedSearchCV in Week 3, Task 1, and serializes it for the deployment API.

Run with:
    python model/train_model.py
"""

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

DATA_PATH = "data/featured_dataset.csv"
MODEL_PATH = "model/model.pkl"
METADATA_PATH = "model/model_metadata.json"
RANDOM_STATE = 42

# Best hyperparameters found via RandomizedSearchCV (Week 3, Task 1)
BEST_PARAMS = {
    "max_depth": 7,
    "max_features": None,
    "min_samples_leaf": 3,
    "min_samples_split": 4,
    "n_estimators": 135,
}


def main():
    df = pd.read_csv(DATA_PATH)
    bool_cols = df.select_dtypes(include="bool").columns
    df[bool_cols] = df[bool_cols].astype(int)

    feature_columns = [c for c in df.columns if c != "Survived"]
    X = df[feature_columns]
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(random_state=RANDOM_STATE, **BEST_PARAMS)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test F1-score: {f1:.4f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    metadata = {
        "model_type": "RandomForestClassifier",
        "hyperparameters": BEST_PARAMS,
        "feature_columns": feature_columns,
        "test_accuracy": round(accuracy, 4),
        "test_f1": round(f1, 4),
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {METADATA_PATH}")


if __name__ == "__main__":
    main()
