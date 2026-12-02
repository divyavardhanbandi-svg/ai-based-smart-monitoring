"""Console monitor: reads the sensor stream and prints/logs alerts."""
import csv
import os
import time
from datetime import datetime

import model as ai
from data_generator import FEATURES, stream

LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "alerts.csv")


def log_alert(reading: dict, score: float):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    new_file = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["time", *FEATURES, "score"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"),
                         *[reading[k] for k in FEATURES], score])


def run(steps: int = 60, delay: float = 0.5):
    detector = ai.load()
    alerts = 0
    print(f"{'TIME':8} | " + " | ".join(f"{k[:6]:>6}" for k in FEATURES) + " | STATUS")
    for i, reading in enumerate(stream()):
        if i >= steps:
            break
        is_anomaly, score = ai.predict(detector, reading)
        status = "ALERT!" if is_anomaly else "ok"
        values = " | ".join(f"{reading[k]:6.1f}" for k in FEATURES)
        print(f"{datetime.now():%H:%M:%S} | {values} | {status} ({score})")
        if is_anomaly:
            alerts += 1
            log_alert(reading, score)
        time.sleep(delay)
    print(f"\nDone. {alerts} anomalies detected in {steps} readings. Log: {LOG_PATH}")


if __name__ == "__main__":
    run()
