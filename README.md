# Diabetes Prediction MLOps Project

A complete MLOps implementation for diabetes prediction using FastAPI, Docker, and Kubernetes. This project predicts diabetes risk based on health metrics using a Random Forest model trained on the Pima Indians Diabetes dataset.

## 🎯 Features

- **Machine Learning Model**: Random Forest classifier trained on Pima Indians Diabetes dataset
- **REST API**: FastAPI-based web service with automatic documentation
- **Containerization**: Docker support for consistent deployments  
- **Orchestration**: Kubernetes manifests for scalable deployments
- **Health Monitoring**: Built-in health checks and monitoring endpoints
- **Auto-scaling**: Horizontal Pod Autoscaler configuration
- **Security**: Non-root container execution and security contexts

## 📊 Model Details

- **Algorithm**: Random Forest Classifier
- **Dataset**: Pima Indians Diabetes Dataset (768 samples)
- **Features**: Pregnancies, Glucose, Blood Pressure, BMI, Age
- **Accuracy**: ~73% on test set
- **Output**: Binary classification (0: Not Diabetic, 1: Diabetic) with probability scores

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker (optional, for containerization)
- Kubernetes cluster (optional, for K8s deployment)

### 1. Clone and Setup

```bash
# Clone the repository
git clone https://github.com/SLSkalski/diabetes-prediction-mlops.git
cd diabetes-prediction-mlops

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python scripts/train_model.py
```

### 3. Run the API Locally

```bash
# Start the API server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Or run directly
python app/main.py
```

Visit http://localhost:8000/docs for interactive API documentation.

### 4. Test the API

```bash
# Run direct tests
python scripts/direct_test.py

# Or test with curl
curl -X POST "http://localhost:8000/predict" \\
     -H "Content-Type: application/json" \\
     -d '{
       "pregnancies": 6,
       "glucose": 148.0,
       "blood_pressure": 72.0,
       "bmi": 33.6,
       "age": 50
     }'
```

## 🐳 Docker Deployment

### Build and Run with Docker

```bash
# Build the Docker image
docker build -t diabetes-prediction-api .

# Run the container
docker run -p 8000:8000 diabetes-prediction-api

# Or use Docker Compose
docker-compose up -d
```

### Test the containerized API

```bash
curl http://localhost:8000/health
```

## ☸️ Kubernetes Deployment

### Prerequisites

- Kubernetes cluster (local or cloud)
- kubectl configured
- NGINX Ingress Controller (for ingress)

### Deploy to Kubernetes

```bash
# Apply all resources at once
kubectl apply -f k8s/all-in-one.yaml

# Or apply individual components
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
kubectl apply -f k8s/ingress.yaml
kubectl apply -f k8s/hpa.yaml

# Check deployment status
kubectl get pods -l app=diabetes-prediction-api
kubectl get service diabetes-prediction-api-service
```

### Access the Application

```bash
# Port forward for local access
kubectl port-forward service/diabetes-prediction-api-service 8080:80

# Or add to /etc/hosts for ingress
echo "127.0.0.1 diabetes-api.local" >> /etc/hosts
```

## 📋 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint with API information |
| `/health` | GET | Health check endpoint |
| `/predict` | POST | Make diabetes predictions |
| `/model/info` | GET | Get model information |
| `/docs` | GET | Interactive API documentation |
| `/redoc` | GET | Alternative API documentation |

## 📝 API Usage Examples

### Health Check
```bash
curl http://localhost:8000/health
```

### Make Prediction
```bash
curl -X POST "http://localhost:8000/predict" \\
     -H "Content-Type: application/json" \\
     -d '{
       "pregnancies": 1,
       "glucose": 85,
       "blood_pressure": 66,
       "bmi": 26.6,
       "age": 31
     }'
```

### Model Information
```bash
curl http://localhost:8000/model/info
```

## 🏗️ Project Structure

```
diabetes-prediction-mlops/
├── app/                          # FastAPI application
│   ├── __init__.py
│   └── main.py                   # Main API application
├── data/                         # Dataset storage
│   └── diabetes.csv              # Pima Indians Diabetes dataset
├── models/                       # Trained models
│   └── random_forest.joblib      # Trained Random Forest model
├── scripts/                      # Utility scripts
│   ├── train_model.py           # Model training script
│   ├── test_api.py              # API testing script
│   └── direct_test.py           # Direct API testing
├── k8s/                         # Kubernetes manifests
│   ├── deployment.yaml          # K8s deployment
│   ├── service.yaml             # K8s service
│   ├── ingress.yaml             # K8s ingress
│   ├── hpa.yaml                 # Horizontal Pod Autoscaler
│   └── all-in-one.yaml          # Combined manifest
├── tests/                       # Test files
├── Dockerfile                   # Docker configuration
├── docker-compose.yml           # Docker Compose configuration
├── requirements.txt             # Python dependencies
├── .dockerignore               # Docker ignore file
├── .gitignore                  # Git ignore file
└── README.md                   # This file
```

## 🧪 Testing

### Unit Tests
```bash
# Run unit tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=app
```

### Load Testing
```bash
# Install hey (HTTP load testing tool)
# Then run load test
hey -n 1000 -c 10 -m POST -H "Content-Type: application/json" \\
    -d '{"pregnancies":6,"glucose":148,"blood_pressure":72,"bmi":33.6,"age":50}' \\
    http://localhost:8000/predict
```

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PYTHONPATH` | Python path | `/app` |
| `PYTHONUNBUFFERED` | Python unbuffered output | `1` |
| `MODEL_PATH` | Path to model file | `models/random_forest.joblib` |

### Model Parameters

You can retrain the model with different parameters:

```bash
# Custom training
RANDOM_STATE=42 N_ESTIMATORS=100 MAX_DEPTH=10 python scripts/train_model.py
```

## 📊 Monitoring and Observability

The application includes:

- Health check endpoints (`/health`)
- Kubernetes liveness and readiness probes
- Horizontal Pod Autoscaling based on CPU/Memory
- Structured logging
- Docker health checks

## 🔒 Security Features

- Non-root user execution in containers
- Read-only root filesystem
- Security contexts in Kubernetes
- Input validation with Pydantic
- CORS support for web applications

## 🚀 CI/CD Pipeline

For a complete MLOps setup, consider adding:

- GitHub Actions for automated testing
- Docker image building and pushing
- Automated model retraining
- Deployment to staging/production environments

Example GitHub Actions workflow structure:
```yaml
name: CI/CD Pipeline
on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    # Test steps...
  
  build:
    runs-on: ubuntu-latest
    # Docker build steps...
  
  deploy:
    runs-on: ubuntu-latest
    # Kubernetes deployment steps...
```

## 📈 Performance

- **Response Time**: < 100ms for predictions
- **Throughput**: ~1000 requests/second (single instance)
- **Resource Usage**: 
  - Memory: ~256MB
  - CPU: ~250m cores

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Pima Indians Diabetes Dataset from the National Institute of Diabetes and Digestive and Kidney Diseases
- FastAPI framework for the excellent API development experience
- Scikit-learn for machine learning capabilities

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/SLSkalski/diabetes-prediction-mlops/issues) page
2. Create a new issue with detailed information
3. Contact the maintainer

---

Made with ❤️ for MLOps practitioners