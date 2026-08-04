# Stress Detection in IT Professionals

A full-stack machine learning application that predicts stress levels (Amused, Neutral, Stressed) in IT professionals using physiological signals — Blood Volume Pulse (BVP), Electrodermal Activity (EDA), Respiration, and Skin Temperature — collected from wearable sensors.

The project trains a Random Forest classifier on physiological feature data, serves predictions through a Flask REST API, and visualizes real-time and historical sensor data through a React dashboard.

## Features

- **ML-based stress classification** — Random Forest model trained on BVP, EDA, respiration, and temperature features (94%+ test accuracy)
- **REST API** — Flask backend serving predictions and test-case sensor data
- **Interactive dashboard** — React + Recharts frontend for visualizing BVP/EDA signal graphs and prediction results
- **Sample test cases** — 10 pre-loaded physiological signal recordings for demo/testing without live sensor data

## Tech Stack

| Layer      | Technology                          |
|------------|--------------------------------------|
| Frontend   | React, Tailwind CSS, Recharts, Axios |
| Backend    | Flask, Flask-CORS                    |
| ML Model   | scikit-learn (Random Forest), pandas, NumPy |
| Data       | WESAD-style physiological signal dataset |

## Project Structure
 ```text
Stress Detection in IT Professionals/
├── client/                 # React frontend
│   └── src/
│       ├── components/     # Dashboard, Graphs, Charts, Nav, etc.
│       ├── API.js          # API client (predict, test cases, results)
│       └── App.jsx
├── server/                 # Flask backend
│   ├── app.py              # API routes
│   ├── model.py            # Model loading & prediction logic
│   └── test_results/       # Sample prediction results (JSON)
├── model/                  # Model training
│   ├── model.ipynb         # Exploratory analysis & feature selection
│   ├── train_model.py      # Training script (generates trained_model.sav)
│   └── data/
│       ├── merged.csv      # Preprocessed feature dataset
│       └── raw_subset/     # Raw BVP/EDA sample recordings
├── requirements.txt
└── README.md
```
## Getting Started

### Prerequisites

- Python 3.9+
- Node.js 16+ and npm

### 1. Train the model

```bash
cd model
pip install pandas numpy scikit-learn
python train_model.py
```

This generates `model/trained_model.sav`, which the API loads at runtime.

### 2. Build the frontend

```bash
cd client
npm install
npm run build
```

### 3. Run the server

```bash
cd server
pip install flask flask_cors
python app.py
```

The app will be available at **http://localhost:5000**.

## API Reference

| Method | Endpoint              | Description                                      |
|--------|------------------------|---------------------------------------------------|
| POST   | `/predict`             | Predicts stress class from physiological features |
| GET    | `/test/<num>`          | Returns raw BVP/EDA signal data for test case `num` (1–10) |
| GET    | `/testresult/<num>`    | Returns the pre-computed prediction result for test case `num` |

**Example: `POST /predict`**
```json
{
  "BVP_mean": 0, "BVP_std": 1, "EDA_phasic_mean": 0.1, "EDA_phasic_min": 0,
  "EDA_smna_min": 0, "EDA_tonic_mean": 1, "Resp_mean": 15, "Resp_std": 2,
  "TEMP_mean": 33, "TEMP_std": 1, "TEMP_slope": 0, "BVP_peak_freq": 1,
  "age": 25, "height": 170, "weight": 65
}
```

**Response:**
```json
{
  "res": [1],
  "prob": [0.15, 0.49, 0.36],
  "labels": { "0": "Amused", "1": "Neutral", "2": "Stressed" }
}
```

## Model

The classifier is a `RandomForestClassifier` (300 estimators) trained on 15 selected features derived from BVP, EDA, respiration, temperature signals, and subject demographics (age, height, weight). Feature selection was based on correlation analysis against the target label (see `model/model.ipynb`).

## License

This project is available for educational and research purposes.
