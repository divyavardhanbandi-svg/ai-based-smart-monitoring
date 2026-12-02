"""AI model: Isolation Forest anomaly detector."""
import os

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_generator import FEATURES, generate_training_data

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "anomaly_model.joblib")


def train(save: bool = True):
    data = generate_training_data()
    pipeline = make_pipeline(
        StandardScaler(),
        IsolationForest(n_estimators=150, contamination=0.03, random_state=42),
    )
    pipeline.fit(data[FEATURES])
    if save:
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        joblib.dump(pipeline, MODEL_PATH)
        print(f"Model trained on {len(data)} samples and saved to {MODEL_PATH}")
    return pipeline


def load():
    if not os.path.exists(MODEL_PATH):
        print("No saved model found - training one now...")
        return train()
    return joblib.load(MODEL_PATH)


def predict(model, reading: dict):
    """Returns (is_anomaly, score). Lower score = more abnormal."""
    row = pd.DataFrame([reading])[FEATURES]
    label = model.predict(row)[0]  # 1 = normal, -1 = anomaly
    score = float(model.decision_function(row)[0])
    return label == -1, round(score, 4)
