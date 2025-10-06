# Stock Market Forecasting API - Deployment Guide

## 🚀 Overview

This deployment module provides a complete **Model Ensembling & Deployment Pipeline** for the hybrid stock market forecasting framework. It transforms trained models (LSTM, Attention-LSTM, CNN+LSTM, Transformer, Lightweight Transformer) into a production-ready real-time/near-real-time service with model versioning, monitoring, and CI/CD-friendly artifacts.

## 📋 Table of Contents

- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Components](#components)
- [Configuration](#configuration)
- [Deployment Options](#deployment-options)
- [API Reference](#api-reference)
- [Monitoring & Observability](#monitoring--observability)
- [Security](#security)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)

## 🏗️ Architecture

### High-Level Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Client Apps   │    │   Load Balancer │    │   API Gateway   │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 │
                    ┌─────────────┴─────────────┐
                    │                           │
            ┌───────▼────────┐         ┌───────▼────────┐
            │  FastAPI API   │         │  Model Server  │
            │   (Port 8000)  │         │                │
            └───────┬────────┘         └───────┬────────┘
                    │                          │
                    └──────────────┬───────────┘
                                   │
                    ┌──────────────▼───────────┐
                    │    Ensemble Engine       │
                    │  ┌─────────────────────┐ │
                    │  │  Simple Averaging   │ │
                    │  │  Weighted Averaging │ │
                    │  │  Stacking (Meta)    │ │
                    │  └─────────────────────┘ │
                    └──────────────┬───────────┘
                                   │
                    ┌──────────────▼───────────┐
                    │     Model Registry       │
                    │  ┌─────────────────────┐ │
                    │  │  LSTM Models        │ │
                    │  │  Transformer Models │ │
                    │  │  CNN+LSTM Models    │ │
                    │  │  Lightweight Trans. │ │
                    │  └─────────────────────┘ │
                    └──────────────────────────┘
```

### Component Overview

| Component | Description | Technology |
|-----------|-------------|------------|
| **FastAPI Service** | REST API with async support | FastAPI, Uvicorn |
| **Ensemble Engine** | Model combination logic | Python, NumPy |
| **Model Server** | Model loading & serving | PyTorch, scikit-learn |
| **Model Registry** | Version management | SQLite, File System |
| **Preprocessing** | Data transformation | scikit-learn, Pandas |
| **Monitoring** | Metrics & observability | Prometheus, Grafana |
| **Storage** | Data persistence | PostgreSQL, Redis |

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+ (for local development)
- Kubernetes cluster (for production deployment)
- 8GB+ RAM, 4+ CPU cores

### 1. Clone and Setup

```bash
git clone <repository-url>
cd stock-market-forecasting/deployment
```

### 2. Quick Start with Docker Compose

```bash
# Make the quickstart script executable
chmod +x examples/quickstart.sh

# Run the quickstart script
./examples/quickstart.sh
```

This will:
- ✅ Build Docker images
- ✅ Start all services (API, Redis, Prometheus, Grafana, PostgreSQL)
- ✅ Run health checks
- ✅ Execute smoke tests
- ✅ Display service URLs and usage information

### 3. Verify Installation

```bash
# Check API health
curl http://localhost:8000/health

# Test prediction endpoint
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json

# View API documentation
open http://localhost:8000/docs
```

### 4. Access Services

| Service | URL | Credentials |
|---------|-----|-------------|
| **API** | http://localhost:8000 | - |
| **API Docs** | http://localhost:8000/docs | - |
| **Prometheus** | http://localhost:9090 | - |
| **Grafana** | http://localhost:3000 | admin/admin123 |
| **Redis** | localhost:6379 | - |
| **PostgreSQL** | localhost:5432 | forecasting/forecasting123 |

## 🧩 Components

### 1. Ensemble Engine (`ensemble_engine.py`)

**Purpose**: Combines predictions from multiple models using various ensemble methods.

**Features**:
- ✅ Simple Averaging
- ✅ Weighted Averaging (performance-based weights)
- ✅ Stacking (meta-learner approach)
- ✅ Configurable ensemble methods
- ✅ Fallback mechanisms
- ✅ Confidence calculation

**Usage**:
```python
from ensemble_engine import EnsembleEngine, EnsembleConfig

# Configure ensemble
config = EnsembleConfig(
    method="weighted_avg",
    weights={
        "lstm": 0.3,
        "transformer": 0.4,
        "cnn_lstm": 0.2,
        "lightweight_transformer": 0.1
    }
)

# Create ensemble engine
engine = EnsembleEngine(config)

# Add predictions
engine.add_prediction(ModelPrediction("lstm", "v1.0", 100.5, 0.8, {}))
engine.add_prediction(ModelPrediction("transformer", "v1.0", 101.2, 0.9, {}))

# Get ensemble prediction
result = engine.get_ensemble_prediction()
print(f"Ensemble prediction: {result['prediction']}")
```

### 2. FastAPI Service (`api/app.py`)

**Purpose**: REST API for real-time stock price predictions.

**Endpoints**:
- `POST /predict` - Single prediction
- `POST /predict_batch` - Batch predictions
- `GET /models` - List available models
- `POST /models/register` - Register new model
- `GET /health` - Health check
- `GET /ready` - Readiness probe
- `GET /metrics` - Prometheus metrics

**Example Request**:
```json
{
  "symbol": "AAPL",
  "as_of": "2024-01-15",
  "window": [[150.25, 151.30, 149.80, 150.95, 45000000, ...]],
  "model": "ensemble",
  "confidence_threshold": 0.7
}
```

**Example Response**:
```json
{
  "request_id": "uuid-here",
  "symbol": "AAPL",
  "predictions": [{
    "date": "2024-01-15",
    "pred_close": 152.35,
    "confidence": 0.85,
    "model": "ensemble",
    "version": "v1.2.3"
  }],
  "meta": {
    "latency_ms": 45.2,
    "model_type": "ensemble",
    "confidence_threshold": 0.7
  },
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### 3. Model Server (`serving/model_server.py`)

**Purpose**: Manages model loading, serving, and lifecycle.

**Features**:
- ✅ Lazy loading of models
- ✅ Thread-safe operations
- ✅ Multiple model architectures (PyTorch, scikit-learn)
- ✅ Automatic preprocessing/postprocessing
- ✅ Memory management
- ✅ Model versioning

**Usage**:
```python
from serving.model_server import ModelServer

# Initialize model server
config = {
    'auto_load': True,
    'max_models': 10,
    'device': 'cpu'
}
server = ModelServer(config)
await server.initialize()

# Make prediction
result = await server.predict(
    model_name='lstm',
    input_data=input_array,
    symbol='AAPL'
)
```

### 4. Model Registry (`registry/registry_integration.py`)

**Purpose**: Manages model versions, metadata, and deployment configurations.

**Features**:
- ✅ Model versioning
- ✅ Metadata management
- ✅ Deployment tracking
- ✅ Model promotion/rollback
- ✅ Audit trails
- ✅ SQLite backend

**Usage**:
```python
from registry.registry_integration import ModelRegistry

# Initialize registry
registry = ModelRegistry(config)
await registry.initialize()

# Register model
model_id = await registry.register_model(
    name='lstm_v2',
    version='2.0.0',
    model_type='lstm',
    path='/path/to/model.pkl',
    metrics={'rmse': 0.08, 'mape': 0.05}
)

# Promote to production
await registry.promote_model('lstm_v2', '2.0.0', 'production')
```

### 5. Preprocessing Service (`serving/preprocess_service.py`)

**Purpose**: Handles data preprocessing and feature engineering.

**Features**:
- ✅ Multiple scalers (Standard, MinMax, Robust)
- ✅ Missing value handling
- ✅ Outlier detection/removal
- ✅ Feature engineering
- ✅ Fast path for real-time inference

**Usage**:
```python
from serving.preprocess_service import PreprocessService

# Initialize service
service = PreprocessService(config)
await service.initialize()

# Preprocess data
processed_data = await service.preprocess_window(
    window=input_window,
    symbol='AAPL',
    fast_path=True
)
```

## ⚙️ Configuration

### Configuration Files

The system uses YAML configuration files with environment variable overrides:

```yaml
# config/api_config.yaml
api:
  host: "0.0.0.0"
  port: 8000
  workers: 4
  log_level: "info"

models:
  auto_load: true
  max_models: 10
  device: "cpu"

ensemble:
  method: "weighted_avg"
  weights:
    lstm: 0.3
    transformer: 0.4
    cnn_lstm: 0.2
    lightweight_transformer: 0.1

preprocessing:
  scaler_type: "standard"
  window_size: 30
  normalize_features: true

registry:
  db_path: "models/registry.db"
  models_dir: "models"

metrics:
  enabled: true
  max_history_size: 10000

security:
  api_key_enabled: false
  rate_limit_enabled: false
```

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `API_HOST` | API host address | `0.0.0.0` |
| `API_PORT` | API port | `8000` |
| `API_WORKERS` | Number of workers | `4` |
| `MODEL_DEVICE` | Device for models | `cpu` |
| `ENVIRONMENT` | Deployment environment | `development` |
| `LOG_LEVEL` | Logging level | `INFO` |
| `REGISTRY_DB_PATH` | Registry database path | `models/registry.db` |
| `MODELS_DIR` | Models directory | `models` |

## 🚀 Deployment Options

### 1. Docker Compose (Development/Staging)

**Best for**: Development, testing, small-scale deployments

```bash
# Start all services
docker-compose -f deployment/docker/docker-compose.yml up -d

# View logs
docker-compose -f deployment/docker/docker-compose.yml logs -f

# Stop services
docker-compose -f deployment/docker/docker-compose.yml down
```

**Services included**:
- API service
- Redis (caching)
- Prometheus (metrics)
- Grafana (visualization)
- PostgreSQL (data storage)
- Nginx (reverse proxy)

### 2. Kubernetes (Production)

**Best for**: Production, high availability, auto-scaling

```bash
# Create namespace
kubectl apply -f deployment/k8s/namespace.yaml

# Apply configurations
kubectl apply -f deployment/k8s/configmap.yaml
kubectl apply -f deployment/k8s/secrets.yaml
kubectl apply -f deployment/k8s/rbac.yaml

# Deploy services
kubectl apply -f deployment/k8s/pvc.yaml
kubectl apply -f deployment/k8s/deployment.yaml
kubectl apply -f deployment/k8s/service.yaml
kubectl apply -f deployment/k8s/hpa.yaml
kubectl apply -f deployment/k8s/network-policy.yaml

# Check deployment status
kubectl get pods -n stock-forecasting
kubectl get services -n stock-forecasting
```

**Features**:
- ✅ Auto-scaling (HPA)
- ✅ Rolling updates
- ✅ Health checks
- ✅ Resource limits
- ✅ Network policies
- ✅ Persistent volumes

### 3. Cloud Deployment

#### AWS EKS
```bash
# Deploy to EKS
eksctl create cluster --name stock-forecasting --region us-west-2
kubectl apply -f deployment/k8s/
```

#### Google GKE
```bash
# Deploy to GKE
gcloud container clusters create stock-forecasting --zone us-central1-a
kubectl apply -f deployment/k8s/
```

#### Azure AKS
```bash
# Deploy to AKS
az aks create --resource-group myResourceGroup --name stock-forecasting
kubectl apply -f deployment/k8s/
```

## 📚 API Reference

### Authentication

Currently, the API supports optional API key authentication:

```bash
# With API key (if enabled)
curl -H "X-API-Key: your-api-key" http://localhost:8000/predict

# Without authentication (default)
curl http://localhost:8000/predict
```

### Rate Limiting

Rate limiting can be enabled in configuration:

```yaml
security:
  rate_limit_enabled: true
  rate_limit_requests: 100
  rate_limit_window: 60  # seconds
```

### Error Handling

The API returns structured error responses:

```json
{
  "error": "Model not found",
  "status_code": 404,
  "timestamp": "2024-01-15T10:30:00Z"
}
```

### Response Codes

| Code | Description |
|------|-------------|
| `200` | Success |
| `400` | Bad Request |
| `401` | Unauthorized |
| `404` | Not Found |
| `422` | Validation Error |
| `500` | Internal Server Error |
| `503` | Service Unavailable |

## 📊 Monitoring & Observability

### Prometheus Metrics

The API exposes comprehensive Prometheus metrics:

```bash
# View metrics
curl http://localhost:8000/metrics
```

**Key Metrics**:
- `api_requests_total` - Total API requests
- `api_request_duration_seconds` - Request duration
- `predictions_total` - Total predictions
- `prediction_latency_seconds` - Prediction latency
- `prediction_confidence` - Prediction confidence scores
- `active_models_total` - Number of active models
- `model_memory_usage_bytes` - Model memory usage

### Grafana Dashboards

Pre-configured dashboards are available at http://localhost:3000:

- **API Performance**: Request rates, latency, error rates
- **Model Performance**: Prediction accuracy, confidence scores
- **System Resources**: CPU, memory, disk usage
- **Business Metrics**: Prediction volumes, model usage

### Health Checks

```bash
# Health check
curl http://localhost:8000/health

# Readiness check
curl http://localhost:8000/ready
```

### Logging

Structured JSON logging with configurable levels:

```json
{
  "timestamp": "2024-01-15T10:30:00Z",
  "level": "INFO",
  "service": "stock-forecasting-api",
  "message": "Prediction completed",
  "request_id": "uuid-here",
  "symbol": "AAPL",
  "latency_ms": 45.2
}
```

## 🔒 Security

### API Security

1. **API Key Authentication** (optional)
2. **Rate Limiting**
3. **CORS Configuration**
4. **Input Validation**
5. **HTTPS Support**

### Container Security

1. **Non-root user**
2. **Read-only filesystem**
3. **Security scanning**
4. **Minimal base images**

### Kubernetes Security

1. **Network Policies**
2. **RBAC**
3. **Pod Security Standards**
4. **Secret Management**

### Security Best Practices

```yaml
# Enable security features
security:
  api_key_enabled: true
  rate_limit_enabled: true
  cors_origins: ["https://yourdomain.com"]
  trusted_hosts: ["yourdomain.com"]

# Use HTTPS in production
deployment:
  ssl_enabled: true
  ssl_cert_path: "/path/to/cert.pem"
  ssl_key_path: "/path/to/key.pem"
```

## 🔧 Troubleshooting

### Common Issues

#### 1. API Not Starting

**Symptoms**: API service fails to start or crashes

**Solutions**:
```bash
# Check logs
docker-compose logs api

# Check configuration
curl http://localhost:8000/health

# Verify dependencies
docker-compose ps
```

#### 2. Models Not Loading

**Symptoms**: No models available, prediction errors

**Solutions**:
```bash
# Check model directory
ls -la models/

# Check model registry
curl http://localhost:8000/models

# Verify model files
file models/staging/*.pkl
```

#### 3. High Memory Usage

**Symptoms**: Out of memory errors, slow performance

**Solutions**:
```bash
# Check memory usage
docker stats

# Reduce model cache size
# In config: models.model_cache_size: 2

# Unload unused models
curl -X POST http://localhost:8000/models/unload -d '{"model_name": "unused_model"}'
```

#### 4. Slow Predictions

**Symptoms**: High latency, timeout errors

**Solutions**:
```bash
# Check system resources
htop

# Enable fast preprocessing
# In request: "fast_path": true

# Optimize model loading
# In config: models.auto_load: false
```

### Debug Mode

Enable debug mode for detailed logging:

```yaml
deployment:
  debug: true

logging:
  level: "DEBUG"
```

### Performance Tuning

#### For High Throughput:
```yaml
api:
  workers: 8

models:
  batch_size: 64
  timeout_seconds: 10

preprocessing:
  fast_path: true
```

#### For Low Latency:
```yaml
models:
  auto_load: true
  model_cache_size: 10

preprocessing:
  remove_outliers: false
  normalize_features: false
```

## 🧪 Testing

### Unit Tests

```bash
# Run unit tests
pytest deployment/tests/ -v

# Run with coverage
pytest deployment/tests/ --cov=deployment --cov-report=html

# Run specific test
pytest deployment/tests/test_ensemble_engine.py::TestSimpleAveragingEnsemble -v
```

### Integration Tests

```bash
# Start services
docker-compose up -d

# Run integration tests
pytest deployment/tests/ -m integration -v

# Test API endpoints
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json
```

### Performance Tests

```bash
# Install locust
pip install locust

# Run performance tests
locust -f deployment/tests/performance_test.py \
  --host=http://localhost:8000 \
  --users=100 \
  --spawn-rate=10 \
  --run-time=5m
```

## 🚀 CI/CD Pipeline

### GitHub Actions

The CI/CD pipeline includes:

1. **Code Quality**: Black, isort, flake8, mypy
2. **Testing**: Unit tests, integration tests
3. **Security**: Trivy vulnerability scanning
4. **Building**: Docker image creation
5. **Deployment**: Staging and production deployments
6. **Monitoring**: Health checks and smoke tests

### Pipeline Stages

```yaml
# .github/workflows/deploy.yml
name: Deploy
on:
  push:
    branches: [main, develop]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run tests
        run: pytest deployment/tests/
  
  build:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - name: Build Docker image
        run: docker build -t stock-forecasting-api .
  
  deploy:
    needs: build
    runs-on: ubuntu-latest
    steps:
      - name: Deploy to Kubernetes
        run: kubectl apply -f deployment/k8s/
```

### Manual Deployment

```bash
# Deploy to staging
kubectl apply -f deployment/k8s/ -l environment=staging

# Deploy to production
kubectl apply -f deployment/k8s/ -l environment=production

# Rollback deployment
kubectl rollout undo deployment/stock-forecasting-api -n stock-forecasting
```

## 📈 Scaling

### Horizontal Scaling

```yaml
# HPA configuration
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: stock-forecasting-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: stock-forecasting-api
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

### Vertical Scaling

```yaml
# Resource limits
resources:
  requests:
    memory: "1Gi"
    cpu: "500m"
  limits:
    memory: "2Gi"
    cpu: "1000m"
```

### Load Balancing

```yaml
# Service configuration
apiVersion: v1
kind: Service
metadata:
  name: stock-forecasting-api
spec:
  type: LoadBalancer
  ports:
  - port: 80
    targetPort: 8000
  selector:
    app: stock-forecasting-api
```

## 🔄 Model Management

### Model Registration

```python
# Register new model
await registry.register_model(
    name='lstm_v3',
    version='3.0.0',
    model_type='lstm',
    path='/path/to/model.pkl',
    metrics={'rmse': 0.06, 'mape': 0.04}
)
```

### Model Promotion

```python
# Promote to staging
await registry.promote_model('lstm_v3', '3.0.0', 'staging')

# Promote to production
await registry.promote_model('lstm_v3', '3.0.0', 'production')
```

### Model Rollback

```python
# Rollback to previous version
await registry.promote_model('lstm_v2', '2.0.0', 'production')
```

### Model Monitoring

```python
# Get model performance
performance = metrics_collector.get_model_performance('lstm_v3', hours=24)
print(f"Accuracy: {performance['average_confidence']}")
print(f"Latency: {performance['average_latency_ms']}ms")
```

## 📝 Contributing

### Development Setup

```bash
# Clone repository
git clone <repository-url>
cd stock-market-forecasting/deployment

# Install dependencies
pip install -r docker/requirements.txt

# Install development dependencies
pip install pytest pytest-asyncio black isort flake8 mypy

# Run tests
pytest tests/ -v

# Format code
black .
isort .

# Lint code
flake8 .
mypy .
```

### Code Style

- Follow PEP 8
- Use type hints
- Write docstrings
- Add unit tests
- Update documentation

### Pull Request Process

1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Run CI checks
5. Submit pull request
6. Address review feedback

## 📞 Support

### Getting Help

- 📖 **Documentation**: This README and inline code docs
- 🐛 **Issues**: GitHub Issues for bug reports
- 💬 **Discussions**: GitHub Discussions for questions
- 📧 **Email**: Contact the development team

### Community

- 🌟 **Star** the repository if you find it useful
- 🍴 **Fork** to contribute improvements
- 📢 **Share** with others who might benefit

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- FastAPI team for the excellent web framework
- PyTorch team for deep learning capabilities
- Prometheus & Grafana for monitoring
- Kubernetes community for container orchestration
- All contributors and users of this project

---

**Happy Forecasting! 📈🚀**

