"""
Deployment Script for Zero-Human ML Agent
PhD-Level ML Platform Deployment
"""

import os
import sys
import subprocess
import json
import logging
from pathlib import Path
from datetime import datetime
import argparse

class MLAgentDeployer:
    """Advanced deployment system for the ML Agent"""
    
    def __init__(self, config_path: str = None):
        self.config_path = config_path
        self.setup_logging()
        self.logger = logging.getLogger("MLAgentDeployer")
        
    def setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('deployment.log')
            ]
        )
    
    def check_requirements(self) -> bool:
        """Check if all requirements are met"""
        self.logger.info("Checking system requirements...")
        
        # Check Python version
        if sys.version_info < (3, 8):
            self.logger.error("Python 3.8+ is required")
            return False
        
        # Check required packages
        required_packages = [
            'pandas', 'numpy', 'scikit-learn', 'xgboost', 'lightgbm',
            'streamlit', 'plotly', 'optuna', 'shap', 'flask'
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package)
            except ImportError:
                missing_packages.append(package)
        
        if missing_packages:
            self.logger.error(f"Missing packages: {missing_packages}")
            return False
        
        self.logger.info("All requirements met")
        return True
    
    def install_dependencies(self) -> bool:
        """Install required dependencies"""
        self.logger.info("Installing dependencies...")
        
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
            ])
            self.logger.info("Dependencies installed successfully")
            return True
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to install dependencies: {e}")
            return False
    
    def setup_directories(self) -> bool:
        """Setup necessary directories"""
        self.logger.info("Setting up directories...")
        
        directories = [
            'uploads', 'outputs', 'models', 'reports', 'cache',
            'logs', 'config', 'data', 'tests'
        ]
        
        try:
            for directory in directories:
                Path(directory).mkdir(exist_ok=True)
                self.logger.info(f"Created directory: {directory}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create directories: {e}")
            return False
    
    def run_tests(self) -> bool:
        """Run comprehensive test suite"""
        self.logger.info("Running test suite...")
        
        try:
            result = subprocess.run([
                sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"
            ], capture_output=True, text=True)
            
            if result.returncode == 0:
                self.logger.info("All tests passed")
                return True
            else:
                self.logger.error(f"Tests failed: {result.stdout}")
                return False
        except Exception as e:
            self.logger.error(f"Failed to run tests: {e}")
            return False
    
    def create_dockerfile(self) -> bool:
        """Create Dockerfile for containerization"""
        self.logger.info("Creating Dockerfile...")
        
        dockerfile_content = """
FROM python:3.9-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    gcc \\
    g++ \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p uploads outputs models reports cache logs

# Expose ports
EXPOSE 8501 5000

# Set environment variables
ENV PYTHONPATH=/app
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Run the application
CMD ["streamlit", "run", "main.py", "--server.port=8501", "--server.address=0.0.0.0"]
"""
        
        try:
            with open('Dockerfile', 'w') as f:
                f.write(dockerfile_content)
            self.logger.info("Dockerfile created successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create Dockerfile: {e}")
            return False
    
    def create_docker_compose(self) -> bool:
        """Create docker-compose.yml for orchestration"""
        self.logger.info("Creating docker-compose.yml...")
        
        compose_content = """
version: '3.8'

services:
  ml-agent:
    build: .
    ports:
      - "8501:8501"
      - "5000:5000"
    volumes:
      - ./uploads:/app/uploads
      - ./outputs:/app/outputs
      - ./models:/app/models
      - ./reports:/app/reports
      - ./cache:/app/cache
      - ./logs:/app/logs
    environment:
      - PYTHONPATH=/app
      - STREAMLIT_SERVER_PORT=8501
      - STREAMLIT_SERVER_ADDRESS=0.0.0.0
    restart: unless-stopped

  ml-agent-api:
    build: .
    command: python src/api.py
    ports:
      - "5000:5000"
    volumes:
      - ./uploads:/app/uploads
      - ./outputs:/app/outputs
      - ./models:/app/models
      - ./reports:/app/reports
      - ./cache:/app/cache
      - ./logs:/app/logs
    environment:
      - PYTHONPATH=/app
      - FLASK_ENV=production
    restart: unless-stopped
    depends_on:
      - ml-agent
"""
        
        try:
            with open('docker-compose.yml', 'w') as f:
                f.write(compose_content)
            self.logger.info("docker-compose.yml created successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create docker-compose.yml: {e}")
            return False
    
    def create_kubernetes_manifests(self) -> bool:
        """Create Kubernetes manifests for production deployment"""
        self.logger.info("Creating Kubernetes manifests...")
        
        # Create k8s directory
        k8s_dir = Path('k8s')
        k8s_dir.mkdir(exist_ok=True)
        
        # Deployment manifest
        deployment_content = """
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-agent
  labels:
    app: ml-agent
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ml-agent
  template:
    metadata:
      labels:
        app: ml-agent
    spec:
      containers:
      - name: ml-agent
        image: ml-agent:latest
        ports:
        - containerPort: 8501
        - containerPort: 5000
        env:
        - name: PYTHONPATH
          value: "/app"
        - name: STREAMLIT_SERVER_PORT
          value: "8501"
        - name: STREAMLIT_SERVER_ADDRESS
          value: "0.0.0.0"
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        volumeMounts:
        - name: data-volume
          mountPath: /app/data
      volumes:
      - name: data-volume
        persistentVolumeClaim:
          claimName: ml-agent-pvc
"""
        
        # Service manifest
        service_content = """
apiVersion: v1
kind: Service
metadata:
  name: ml-agent-service
spec:
  selector:
    app: ml-agent
  ports:
  - name: streamlit
    port: 8501
    targetPort: 8501
  - name: api
    port: 5000
    targetPort: 5000
  type: LoadBalancer
"""
        
        # PersistentVolumeClaim manifest
        pvc_content = """
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: ml-agent-pvc
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 10Gi
"""
        
        try:
            with open(k8s_dir / 'deployment.yaml', 'w') as f:
                f.write(deployment_content)
            with open(k8s_dir / 'service.yaml', 'w') as f:
                f.write(service_content)
            with open(k8s_dir / 'pvc.yaml', 'w') as f:
                f.write(pvc_content)
            self.logger.info("Kubernetes manifests created successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create Kubernetes manifests: {e}")
            return False
    
    def create_configuration_files(self) -> bool:
        """Create configuration files"""
        self.logger.info("Creating configuration files...")
        
        # Default configuration
        default_config = {
            "data": {
                "max_missing_threshold": 0.3,
                "outlier_method": "iqr",
                "correlation_threshold": 0.95,
                "scaling_method": "standard"
            },
            "features": {
                "enable_polynomial_features": True,
                "enable_interaction_features": True,
                "max_features": 100,
                "feature_selection_method": "mutual_info"
            },
            "models": {
                "enable_hyperparameter_optimization": True,
                "optimization_trials": 100,
                "cv_folds": 5,
                "test_size": 0.2
            },
            "system": {
                "log_level": "INFO",
                "max_memory_usage": 0.8,
                "parallel_processing": True
            }
        }
        
        try:
            with open('config/default.json', 'w') as f:
                json.dump(default_config, f, indent=2)
            self.logger.info("Configuration files created successfully")
            return True
        except Exception as e:
            self.logger.error(f"Failed to create configuration files: {e}")
            return False
    
    def build_docker_image(self) -> bool:
        """Build Docker image"""
        self.logger.info("Building Docker image...")
        
        try:
            subprocess.check_call([
                "docker", "build", "-t", "ml-agent:latest", "."
            ])
            self.logger.info("Docker image built successfully")
            return True
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to build Docker image: {e}")
            return False
    
    def deploy_local(self) -> bool:
        """Deploy locally"""
        self.logger.info("Deploying locally...")
        
        try:
            # Start Streamlit app
            subprocess.Popen([
                sys.executable, "-m", "streamlit", "run", "main.py",
                "--server.port=8501", "--server.address=0.0.0.0"
            ])
            
            # Start API server
            subprocess.Popen([
                sys.executable, "src/api.py"
            ])
            
            self.logger.info("Local deployment started successfully")
            self.logger.info("Streamlit app: http://localhost:8501")
            self.logger.info("API server: http://localhost:5000")
            return True
        except Exception as e:
            self.logger.error(f"Failed to deploy locally: {e}")
            return False
    
    def deploy_docker(self) -> bool:
        """Deploy using Docker"""
        self.logger.info("Deploying with Docker...")
        
        try:
            subprocess.check_call(["docker-compose", "up", "-d"])
            self.logger.info("Docker deployment started successfully")
            return True
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to deploy with Docker: {e}")
            return False
    
    def deploy_kubernetes(self) -> bool:
        """Deploy to Kubernetes"""
        self.logger.info("Deploying to Kubernetes...")
        
        try:
            subprocess.check_call(["kubectl", "apply", "-f", "k8s/"])
            self.logger.info("Kubernetes deployment started successfully")
            return True
        except subprocess.CalledProcessError as e:
            self.logger.error(f"Failed to deploy to Kubernetes: {e}")
            return False
    
    def run_deployment(self, mode: str = "local") -> bool:
        """Run complete deployment"""
        self.logger.info(f"Starting deployment in {mode} mode...")
        
        steps = [
            ("Check requirements", self.check_requirements),
            ("Install dependencies", self.install_dependencies),
            ("Setup directories", self.setup_directories),
            ("Create configuration files", self.create_configuration_files),
            ("Run tests", self.run_tests),
        ]
        
        if mode in ["docker", "kubernetes"]:
            steps.extend([
                ("Create Dockerfile", self.create_dockerfile),
                ("Create docker-compose", self.create_docker_compose),
            ])
        
        if mode == "kubernetes":
            steps.append(("Create Kubernetes manifests", self.create_kubernetes_manifests))
        
        # Run setup steps
        for step_name, step_func in steps:
            self.logger.info(f"Running: {step_name}")
            if not step_func():
                self.logger.error(f"Failed at step: {step_name}")
                return False
        
        # Deploy based on mode
        if mode == "local":
            return self.deploy_local()
        elif mode == "docker":
            return self.build_docker_image() and self.deploy_docker()
        elif mode == "kubernetes":
            return self.build_docker_image() and self.deploy_kubernetes()
        else:
            self.logger.error(f"Unknown deployment mode: {mode}")
            return False

def main():
    parser = argparse.ArgumentParser(description="Deploy Zero-Human ML Agent")
    parser.add_argument("--mode", choices=["local", "docker", "kubernetes"], 
                       default="local", help="Deployment mode")
    parser.add_argument("--config", help="Configuration file path")
    
    args = parser.parse_args()
    
    deployer = MLAgentDeployer(args.config)
    
    if deployer.run_deployment(args.mode):
        print("✅ Deployment completed successfully!")
        print(f"🌐 Access the application at: http://localhost:8501")
        print(f"🔌 API available at: http://localhost:5000")
    else:
        print("❌ Deployment failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()
