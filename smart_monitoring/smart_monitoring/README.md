# AI-Based Smart Monitoring

A simple base project that monitors sensor data (temperature, humidity,
vibration, power) and uses an **Isolation Forest** machine-learning model to
detect abnormal behaviour in real time.

## Features
- Simulated live sensor stream with randomly injected faults
- AI anomaly detection (scikit-learn Isolation Forest)
- Console monitor that logs alerts to `logs/alerts.csv`
- Live web dashboard (Flask + Chart.js) with charts and an alert table

## Project structure
```
smart_monitoring/
├── main.py             # entry point (train / monitor / dashboard)
├── data_generator.py   # simulated sensors + training data
├── model.py            # train / load / predict
├── monitor.py          # console monitoring + CSV alert log
├── app.py              # Flask dashboard backend
├── templates/index.html
└── requirements.txt
```

## Setup
```
pip install -r requirements.txt
```

## Run
```
python main.py train       # trains and saves models/anomaly_model.joblib
python main.py monitor     # console monitoring
python main.py dashboard   # open http://127.0.0.1:5000
```

## How it works
1. The model is trained only on normal readings, so it learns what "normal" looks like.
2. Each new reading is scaled and scored by the Isolation Forest.
3. Readings that are easy to isolate (far from normal) are flagged as anomalies.

## Ideas to extend
- Replace `data_generator.stream()` with real sensors (Arduino/Raspberry Pi, MQTT) or `psutil` system metrics
- Add email/SMS/Telegram alerts
- Store readings in a database (SQLite)
- Try other models (One-Class SVM, LSTM autoencoder)
