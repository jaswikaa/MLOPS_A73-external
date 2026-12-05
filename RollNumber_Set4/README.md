# SET 4 – Air Quality Classification MLOps

## Dataset
`set4_air_quality.csv`; target: `air_quality`; inputs: temperature_c, humidity_pct, pm25, pm10, no2, wind_speed.

## Setup
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
pip install -r requirements.txt
```

## Run EDA
```bash
python src/eda.py
```
Outputs: `artifacts/class_distribution.png`, `artifacts/pm25_vs_air_quality.png`.

## Train, compare and log with MLflow
```bash
python src/train.py
mlflow ui --host 127.0.0.1 --port 5000
```
Open http://127.0.0.1:5000. Two runs are logged: Logistic Regression and Random Forest. The model with the highest macro-F1 is saved as `artifacts/best_model.joblib`.

## Orchestration
```bash
python src/pipeline.py
```
This runs data loading, preprocessing, training and evaluation in sequence. This is a lightweight Python orchestration alternative to Kubeflow Pipelines.

## Tests / CI
```bash
pytest -q
```
GitHub Actions runs syntax validation and tests on every push and pull request. Training tests also check that both models run and produce valid metrics.

## FastAPI
```bash
uvicorn src.api:app --reload
```
Open http://127.0.0.1:8000/docs. POST `/predict` with:
```json
{
  "temperature_c": 28.5,
  "humidity_pct": 60,
  "pm25": 35,
  "pm10": 65,
  "no2": 20,
  "wind_speed": 8
}
```

## Docker
```bash
docker build -t air-quality-api .
docker run -p 8000:8000 air-quality-api
```
Test at http://localhost:8000/docs.

## Workflow
CSV -> EDA -> preprocessing -> train two classifiers -> evaluate -> MLflow tracking -> select best model -> FastAPI -> Docker deployment.
GitHub push -> CI code validation -> tests -> model performance validation.
