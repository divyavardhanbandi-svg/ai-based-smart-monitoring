"""Web dashboard: live sensor charts + anomaly alerts."""
from collections import deque
from datetime import datetime

from flask import Flask, jsonify, render_template

import model as ai
from data_generator import FEATURES, stream

app = Flask(__name__)
detector = ai.load()
readings = stream()
history = deque(maxlen=60)
alerts = deque(maxlen=10)


@app.route("/")
def index():
    return render_template("index.html", features=FEATURES)


@app.route("/api/next")
def next_reading():
    reading = next(readings)
    is_anomaly, score = ai.predict(detector, reading)
    entry = {"time": datetime.now().strftime("%H:%M:%S"), **reading,
             "anomaly": bool(is_anomaly), "score": score}
    history.append(entry)
    if is_anomaly:
        alerts.appendleft(entry)
    return jsonify({"latest": entry, "alerts": list(alerts)})


if __name__ == "__main__":
    app.run(debug=False, port=5000)
