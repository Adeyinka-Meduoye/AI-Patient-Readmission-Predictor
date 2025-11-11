# deployment_api.py
# -----------------
# Step 4: Deploy the trained model as a simple FastAPI endpoint.

from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Patient Readmission Predictor API")

# Load model
model = joblib.load("models/readmission_model.pkl")

@app.post("/predict")
def predict_readmission(data: dict):
    """
    Accepts patient details as JSON and returns readmission prediction.
    Example Input:
    {
        "Age": 60,
        "Gender": "F",
        "BMI": 25.3,
        "Diagnosis": "Diabetes",
        "LabResult": 6.8,
        "DaysInHospital": 5
    }
    """
    df = pd.DataFrame([data])
    prediction = model.predict(df)[0]
    result = "High Risk" if prediction == 1 else "Low Risk"
    return {"Readmission Risk": result}
