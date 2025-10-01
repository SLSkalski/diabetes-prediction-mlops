from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
from pathlib import Path
from typing import Dict, Any
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Define paths
MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "random_forest.joblib"

# Load model at startup
try:
    model_data = joblib.load(MODEL_PATH)
    model = model_data["model"]
    features = model_data["features"]
    logger.info(f"Model loaded successfully from {MODEL_PATH}")
    logger.info(f"Expected features: {features}")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    model = None
    features = None

# Create FastAPI app
app = FastAPI(
    title="Diabetes Prediction API",
    description="A machine learning API for predicting diabetes based on health metrics",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Request model
class PredictionRequest(BaseModel):
    pregnancies: int = Field(ge=0, le=17, description="Number of pregnancies")
    glucose: float = Field(ge=0, le=200, description="Plasma glucose concentration")
    blood_pressure: float = Field(ge=0, le=122, description="Diastolic blood pressure (mm Hg)")
    bmi: float = Field(ge=10.0, le=67.1, description="Body mass index (weight in kg/(height in m)^2)")
    age: int = Field(ge=18, le=81, description="Age in years")

    class Config:
        schema_extra = {
            "example": {
                "pregnancies": 6,
                "glucose": 148.0,
                "blood_pressure": 72.0,
                "bmi": 33.6,
                "age": 50
            }
        }

# Response model
class PredictionResponse(BaseModel):
    prediction: int = Field(description="Prediction result (0: Not diabetic, 1: Diabetic)")
    probability: float = Field(description="Probability of being diabetic")
    risk_level: str = Field(description="Risk level categorization")

# Health check endpoint
@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return {
        "status": "healthy",
        "model_status": model_status,
        "version": "1.0.0"
    }

# Root endpoint
@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Diabetes Prediction API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health"
    }

# Prediction endpoint
@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict_diabetes(request: PredictionRequest) -> PredictionResponse:
    """
    Predict diabetes based on health metrics
    
    - **pregnancies**: Number of pregnancies
    - **glucose**: Plasma glucose concentration
    - **blood_pressure**: Diastolic blood pressure (mm Hg)
    - **bmi**: Body mass index
    - **age**: Age in years
    """
    
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Prepare input data
        input_data = np.array([
            request.pregnancies,
            request.glucose,
            request.blood_pressure,
            request.bmi,
            request.age
        ]).reshape(1, -1)
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        probability = model.predict_proba(input_data)[0][1]  # Probability of class 1 (diabetic)
        
        # Determine risk level
        if probability < 0.3:
            risk_level = "Low"
        elif probability < 0.7:
            risk_level = "Medium"
        else:
            risk_level = "High"
        
        logger.info(f"Prediction made: {prediction}, probability: {probability:.4f}")
        
        return PredictionResponse(
            prediction=int(prediction),
            probability=round(float(probability), 4),
            risk_level=risk_level
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

# Model info endpoint
@app.get("/model/info", tags=["Model"])
async def get_model_info():
    """Get information about the loaded model"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    return {
        "model_type": type(model).__name__,
        "features": features,
        "n_features": len(features),
        "model_params": model.get_params()
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)