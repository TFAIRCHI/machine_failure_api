from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import pandas as pd

app = FastAPI(
    title="Asset Failure Prediction API",
    description="FastAPI deployment for XGBoost asset failure prediction",
    version="1.0.0",
)

model = joblib.load("xgb_smote_pipeline.pkl")

class AssetInput(BaseModel):
    air_temperature_k: float = Field(..., alias="Air temperature [K]")
    process_temperature_k: float = Field(..., alias="Process temperature [K]")
    rotational_speed_rpm: float = Field(..., alias="Rotational speed [rpm]")
    torque_nm: float = Field(..., alias="Torque [Nm]")
    tool_wear_min: float = Field(..., alias="Tool wear [min]")

    class Config:
        allow_population_by_field_name = True

@app.get("/")
def root():
    return {"message": "Asset Failure Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(input_data: AssetInput):
    df = pd.DataFrame(
        [
            {
                "Air temperature [K]": input_data.air_temperature_k,
                "Process temperature [K]": input_data.process_temperature_k,
                "Rotational speed [rpm]": input_data.rotational_speed_rpm,
                "Torque [Nm]": input_data.torque_nm,
                "Tool wear [min]": input_data.tool_wear_min,
            }
        ]
    )

    prediction = int(model.predict(df)[0])
    probability = float(model.predict_proba(df)[0][1])

    return {
        "prediction": prediction,
        "failure_probability": round(probability, 4),
        "prediction_label": "Machine Failure" if prediction == 1 else "No Machine Failure",
    }
