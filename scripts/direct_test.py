"""
Direct test script for the FastAPI application
This tests the API directly without requiring a running server
"""

from fastapi.testclient import TestClient
import sys
import os

# Add the parent directory to the path so we can import the app
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from app.main import app

# Create test client
client = TestClient(app)

def test_health_check():
    """Test health check endpoint"""
    print("Testing health check...")
    response = client.get("/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_root():
    """Test root endpoint"""
    print("Testing root endpoint...")
    response = client.get("/")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_model_info():
    """Test model info endpoint"""
    print("Testing model info...")
    response = client.get("/model/info")
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        info = response.json()
        print(f"Model type: {info['model_type']}")
        print(f"Features: {info['features']}")
        print(f"Number of features: {info['n_features']}")
    else:
        print(f"Error: {response.text}")
    print()

def test_prediction():
    """Test prediction endpoint"""
    print("Testing prediction...")
    
    # Test case 1: High risk patient
    test_data_high_risk = {
        "pregnancies": 6,
        "glucose": 148.0,
        "blood_pressure": 72.0,
        "bmi": 33.6,
        "age": 50
    }
    
    response = client.post("/predict", json=test_data_high_risk)
    print(f"High risk test - Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Prediction: {result['prediction']} ({'Diabetic' if result['prediction'] == 1 else 'Not Diabetic'})")
        print(f"Probability: {result['probability']}")
        print(f"Risk Level: {result['risk_level']}")
    else:
        print(f"Error: {response.text}")
    print()
    
    # Test case 2: Low risk patient
    test_data_low_risk = {
        "pregnancies": 1,
        "glucose": 85.0,
        "blood_pressure": 66.0,
        "bmi": 26.6,
        "age": 31
    }
    
    response = client.post("/predict", json=test_data_low_risk)
    print(f"Low risk test - Status: {response.status_code}")
    if response.status_code == 200:
        result = response.json()
        print(f"Prediction: {result['prediction']} ({'Diabetic' if result['prediction'] == 1 else 'Not Diabetic'})")
        print(f"Probability: {result['probability']}")
        print(f"Risk Level: {result['risk_level']}")
    else:
        print(f"Error: {response.text}")
    print()

if __name__ == "__main__":
    print("=== Direct API Testing ===")
    try:
        test_health_check()
        test_root()
        test_model_info()
        test_prediction()
        print("All tests completed successfully!")
    except Exception as e:
        print(f"Test error: {e}")
        import traceback
        traceback.print_exc()