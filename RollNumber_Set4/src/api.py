import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Air Quality Classification API")
model = joblib.load("artifacts/best_model.joblib")

class AirQualityInput(BaseModel):
    temperature_c: float = Field(..., example=28.5)
    humidity_pct: float = Field(..., example=60.0)
    pm25: float = Field(..., example=35.0)
    pm10: float = Field(..., example=65.0)
    no2: float = Field(..., example=20.0)
    wind_speed: float = Field(..., example=8.0)

@app.get("/")
def home():
    return {"message": "Air Quality Classification API is running"}

@app.post("/predict")
def predict(data: AirQualityInput):
    row = pd.DataFrame([data.model_dump()])
    prediction = model.predict(row)[0]
    return {"predicted_air_quality": str(prediction)}
