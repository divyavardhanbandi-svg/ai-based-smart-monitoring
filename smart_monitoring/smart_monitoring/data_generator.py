"""Simulated sensor data for the smart monitoring system.

Sensors: temperature (C), humidity (%), vibration (mm/s), power (W).
Normal behaviour is generated with small random noise; anomalies are
injected as spikes / drifts so the AI model has something to detect.
"""
import numpy as np
import pandas as pd

FEATURES = ["temperature", "humidity", "vibration", "power"]


def normal_reading(rng: np.random.Generator) -> dict:
    return {
        "temperature": rng.normal(45, 2.0),
        "humidity": rng.normal(50, 4.0),
        "vibration": rng.normal(2.0, 0.3),
        "power": rng.normal(300, 15),
    }


def anomalous_reading(rng: np.random.Generator) -> dict:
    """A normal reading with one or two sensors going out of range."""
    reading = normal_reading(rng)
    for sensor in rng.choice(FEATURES, size=rng.integers(1, 3), replace=False):
        if sensor == "temperature":
            reading[sensor] += rng.choice([-1, 1]) * rng.uniform(12, 25)
        elif sensor == "humidity":
            reading[sensor] += rng.choice([-1, 1]) * rng.uniform(25, 40)
        elif sensor == "vibration":
            reading[sensor] += rng.uniform(3, 8)
        elif sensor == "power":
            reading[sensor] += rng.choice([-1, 1]) * rng.uniform(100, 200)
    return reading


def generate_training_data(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Mostly normal data (the model learns what 'normal' looks like)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([normal_reading(rng) for _ in range(n)])[FEATURES]


def stream(anomaly_rate: float = 0.08, seed=None):
    """Infinite generator of live readings with occasional anomalies."""
    rng = np.random.default_rng(seed)
    while True:
        reading = anomalous_reading(rng) if rng.random() < anomaly_rate else normal_reading(rng)
        yield {k: round(float(v), 2) for k, v in reading.items()}
