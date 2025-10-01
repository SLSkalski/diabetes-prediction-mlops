#!/usr/bin/env python3
"""
Deployment script for the Diabetes Prediction MLOps project.
Helps with local development, Docker, and Kubernetes deployments.
"""

import subprocess
import sys
import os
import time
from pathlib import Path

def run_command(cmd, shell=True, check=True):
    """Run a shell command and handle errors"""
    print(f"Running: {cmd}")
    try:
        result = subprocess.run(cmd, shell=shell, check=check, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {cmd}")
        print(f"Error: {e.stderr}")
        return None

def check_prerequisites():
    """Check if required tools are installed"""
    tools = {
        'python': 'python --version',
        'docker': 'docker --version',
        'kubectl': 'kubectl version --client=true',
        'git': 'git --version'
    }
    
    available = {}
    for tool, cmd in tools.items():
        result = run_command(cmd, check=False)
        available[tool] = result is not None and result.returncode == 0
        status = "✓" if available[tool] else "✗"
        print(f"{status} {tool}: {'Available' if available[tool] else 'Not found'}")
    
    return available

def setup_local():
    """Set up local development environment"""
    print("\n🚀 Setting up local development environment...")
    
    # Create virtual environment if it doesn't exist
    if not Path("venv").exists():
        print("Creating virtual environment...")
        run_command("python -m venv venv")
    
    # Install dependencies
    print("Installing dependencies...")
    if sys.platform.startswith('win'):
        run_command("venv\\Scripts\\pip install -r requirements.txt")
    else:
        run_command("source venv/bin/activate && pip install -r requirements.txt")
    
    # Train model if it doesn't exist
    if not Path("models/random_forest.joblib").exists():
        print("Training model...")
        if sys.platform.startswith('win'):
            run_command("venv\\Scripts\\python scripts/train_model.py")
        else:
            run_command("source venv/bin/activate && python scripts/train_model.py")
    
    print("✅ Local setup completed!")
    print("Run the API with: python app/main.py")

def run_local():
    """Run the API locally"""
    print("\n🏃 Starting local API server...")
    if sys.platform.startswith('win'):
        run_command("venv\\Scripts\\python app/main.py", check=False)
    else:
        run_command("source venv/bin/activate && python app/main.py", check=False)

def test_local():
    """Test the local API"""
    print("\n🧪 Testing local API...")
    if sys.platform.startswith('win'):
        run_command("venv\\Scripts\\python scripts/direct_test.py")
    else:
        run_command("source venv/bin/activate && python scripts/direct_test.py")

def build_docker():
    """Build Docker image"""
    print("\n🐳 Building Docker image...")
    run_command("docker build -t diabetes-prediction-api .")
    print("✅ Docker image built successfully!")

def run_docker():
    """Run Docker container"""
    print("\n🐳 Running Docker container...")
    print("Stopping any existing containers...")
    run_command("docker stop diabetes-api", check=False)
    run_command("docker rm diabetes-api", check=False)
    
    print("Starting new container...")
    run_command("docker run -d --name diabetes-api -p 8000:8000 diabetes-prediction-api")
    
    print("Waiting for container to start...")
    time.sleep(5)
    
    print("Testing Docker container...")
    result = run_command("curl -f http://localhost:8000/health", check=False)
    if result and result.returncode == 0:
        print("✅ Docker container is running successfully!")
        print("API available at: http://localhost:8000")
        print("Documentation at: http://localhost:8000/docs")
    else:
        print("❌ Docker container failed to start properly")

def deploy_k8s():
    """Deploy to Kubernetes"""
    print("\n☸️ Deploying to Kubernetes...")
    
    # Check if kubectl is available
    if not run_command("kubectl cluster-info", check=False):
        print("❌ Cannot connect to Kubernetes cluster")
        return
    
    print("Applying Kubernetes manifests...")
    run_command("kubectl apply -f k8s/all-in-one.yaml")
    
    print("Waiting for deployment...")
    time.sleep(10)
    
    print("Checking deployment status...")
    run_command("kubectl get pods -l app=diabetes-prediction-api")
    run_command("kubectl get service diabetes-prediction-api-service")
    
    print("✅ Kubernetes deployment completed!")
    print("To access the API, run:")
    print("kubectl port-forward service/diabetes-prediction-api-service 8080:80")

def clean_all():
    """Clean up all deployments"""
    print("\n🧹 Cleaning up all deployments...")
    
    # Stop Docker containers
    print("Stopping Docker containers...")
    run_command("docker stop diabetes-api", check=False)
    run_command("docker rm diabetes-api", check=False)
    
    # Remove Kubernetes resources
    print("Removing Kubernetes resources...")
    run_command("kubectl delete -f k8s/all-in-one.yaml", check=False)
    
    print("✅ Cleanup completed!")

def main():
    """Main deployment script"""
    if len(sys.argv) < 2:
        print("Usage: python scripts/deploy.py [command]")
        print("\nAvailable commands:")
        print("  check       - Check prerequisites")
        print("  setup       - Set up local development environment")
        print("  run         - Run API locally")
        print("  test        - Test local API")
        print("  docker      - Build and run Docker container")
        print("  k8s         - Deploy to Kubernetes")
        print("  clean       - Clean up all deployments")
        return
    
    command = sys.argv[1].lower()
    
    print("🏥 Diabetes Prediction MLOps Deployment Script")
    print("=" * 50)
    
    if command == "check":
        check_prerequisites()
    elif command == "setup":
        setup_local()
    elif command == "run":
        run_local()
    elif command == "test":
        test_local()
    elif command == "docker":
        prerequisites = check_prerequisites()
        if not prerequisites.get('docker', False):
            print("❌ Docker is required but not found")
            return
        build_docker()
        run_docker()
    elif command == "k8s":
        prerequisites = check_prerequisites()
        if not prerequisites.get('kubectl', False):
            print("❌ kubectl is required but not found")
            return
        deploy_k8s()
    elif command == "clean":
        clean_all()
    else:
        print(f"Unknown command: {command}")
        print("Run 'python scripts/deploy.py' for usage information")

if __name__ == "__main__":
    main()