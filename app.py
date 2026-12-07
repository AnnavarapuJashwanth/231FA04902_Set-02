
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="Employee Attrition Prediction API",
    description="Predict whether an employee is likely to leave the company",
    version="1.0"
)

# Load the trained ML model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "best_model.joblib"

model = joblib.load(MODEL_PATH)


# Define employee input details
class EmployeeData(BaseModel):
    age: float
    monthly_salary: float
    years_at_company: float
    job_satisfaction: float
    commute_distance_km: float
    overtime: str
    department: str


# Home endpoint
@app.get("/")
def home():
    return {
        "message": "Employee Attrition Prediction API is running"
    }


# Health check endpoint
@app.get("/health")
def health():
    return {"status": "healthy"}


# Prediction endpoint
@app.post("/predict")
def predict_attrition(employee: EmployeeData):

    try:
        # Convert employee details into DataFrame
        input_data = pd.DataFrame([employee.model_dump()])

        # Predict attrition
        prediction = model.predict(input_data)[0]

        # Convert prediction into Yes or No
        result = "Yes" if int(prediction) == 1 else "No"

        return {
            "prediction": result,
            "message": (
                "Employee is likely to leave"
                if result == "Yes"
                else "Employee is likely to stay"
            )
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
