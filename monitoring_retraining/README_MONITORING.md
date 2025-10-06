# Real-time Monitoring & Automated Retraining Pipeline

A comprehensive MLOps pipeline for monitoring stock market forecasting models, detecting drift, and automating retraining processes.

## 🎯 Overview

This pipeline provides end-to-end monitoring and retraining capabilities for deep learning stock market forecasting models, including:

- **Real-time Monitoring**: Track model performance, data quality, and system health
- **Drift Detection**: Detect data and concept drift using multiple statistical methods
- **Automated Retraining**: Trigger and orchestrate model retraining based on drift detection
- **Model Validation**: Comprehensive validation suite for candidate models
- **Alert Management**: Multi-channel alerting (Slack, email, webhooks)
- **Model Registry**: Version control and promotion management for models

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Sources  │    │  Model Serving  │    │   Monitoring    │
│                 │    │                 │    │                 │
│ • NSE API       │───▶│ • FastAPI       │───▶│ • Prometheus    │
│ • Yahoo Finance │    │ • Model Registry│    │ • Grafana       │
│ • Twitter       │    │ • Load Balancer │    │ • Metrics       │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Data Pipeline │    │   Predictions   │    │  Drift Detection│
│                 │    │                 │    │                 │
│ • Ingestion     │    │ • Real-time     │    │ • PSI           │
│ • Preprocessing │    │ • Batch         │    │ • KS Test       │
│ • Feature Eng.  │    │ • Logging       │    │ • ADWIN         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Retraining    │    │   Validation    │    │   Alerting      │
│                 │    │                 │    │                 │
│ • Orchestration │    │ • Test Suite    │    │ • Slack         │
│ • Data Sampling │    │ • Gating Rules  │    │ • Email         │
│ • Model Training│    │ • Metrics       │    │ • Webhooks      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

## 📁 Directory Structure

```
monitoring_retraining/
├── ingestion/                    # Data ingestion and logging
│   ├── predictor_logger.py      # Log inference requests
│   └── prediction_sink.py       # Append-only prediction storage
├── monitoring/                   # Monitoring and drift detection
│   ├── metrics_collector.py     # Collect and export metrics
│   ├── drift_detector.py        # Drift detection algorithms
│   ├── alert_manager.py         # Alert management system
│   └── drift_check.py           # CLI for drift detection
├── retrain/                      # Retraining orchestration
│   ├── data_sampler.py          # Data sampling and splitting
│   ├── retrain_manager.py       # Retraining orchestration
│   └── validation_suite.py      # Model validation tests
├── registry/                     # Model registry and versioning
│   ├── model_registry_integration.py  # Registry integration
│   └── candidate_db.py          # Candidate model database
├── infra/                        # Infrastructure and deployment
│   ├── airflow_dags.py          # Airflow DAGs
│   ├── prefect_flows.py         # Prefect flows
│   └── kubernetes_manifests.yaml # K8s deployment manifests
├── tests/                        # Unit and integration tests
│   ├── test_drift_detection.py  # Drift detection tests
│   ├── test_retraining.py       # Retraining tests
│   └── test_monitoring.py       # Monitoring tests
├── monitoring_config.yaml        # Configuration file
└── README_MONITORING.md         # This documentation
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt

# Install monitoring dependencies
pip install prometheus-client grafana-api slack-sdk

# Install workflow orchestration (choose one)
pip install apache-airflow  # For Airflow
# OR
pip install prefect         # For Prefect
```

### 2. Configuration

Copy and customize the configuration file:

```bash
cp monitoring_config.yaml monitoring_config_local.yaml
# Edit monitoring_config_local.yaml with your settings
```

### 3. Initialize Components

```bash
# Initialize model registry
python -m monitoring_retraining.registry.model_registry_integration --init

# Set up reference data
python -m monitoring_retraining.monitoring.drift_detector --setup-reference

# Start metrics collection
python -m monitoring_retraining.monitoring.metrics_collector --start
```

### 4. Deploy Infrastructure

#### Using Kubernetes:

```bash
# Apply Kubernetes manifests
kubectl apply -f infra/kubernetes_manifests.yaml

# Check deployment status
kubectl get pods -n mlops
```

#### Using Airflow:

```bash
# Copy DAGs to Airflow directory
cp infra/airflow_dags.py $AIRFLOW_HOME/dags/

# Start Airflow
airflow webserver --port 8080
airflow scheduler
```

#### Using Prefect:

```bash
# Deploy Prefect flows
python infra/prefect_flows.py

# Start Prefect server
prefect server start
```

## 📊 Monitoring Components

### 1. Metrics Collection

The `MetricsCollector` continuously collects and exports metrics:

```python
from monitoring_retraining.monitoring.metrics_collector import MetricsCollector

collector = MetricsCollector(config)
metrics = collector.collect_performance_metrics(days=7)
```

**Key Metrics:**
- **Performance**: RMSE, MAPE, Directional Accuracy, Sharpe Ratio
- **System**: Latency, Throughput, Error Rate, Availability
- **Business**: P&L, Risk Metrics, Trading Performance

### 2. Drift Detection

Multiple drift detection methods are available:

```python
from monitoring_retraining.monitoring.drift_detector import DriftDetector

detector = DriftDetector(config)
drift_results = detector.detect_drift(
    reference_path="/data/reference",
    current_data_path="/data/current",
    threshold=0.1
)
```

**Detection Methods:**
- **PSI (Population Stability Index)**: Detects distribution shifts
- **KS Test**: Kolmogorov-Smirnov test for distribution differences
- **ADWIN**: Adaptive windowing for concept drift
- **Multivariate**: Detects drift in feature relationships
- **Outlier Detection**: Identifies anomalous data points

### 3. Alert Management

Multi-channel alerting system:

```python
from monitoring_retraining.monitoring.alert_manager import AlertManager

alert_manager = AlertManager(config)
alert_manager.send_alert(
    severity='high',
    message='Data drift detected',
    details=drift_results
)
```

**Alert Channels:**
- **Slack**: Real-time notifications to channels
- **Email**: Detailed reports to stakeholders
- **Webhooks**: Integration with external systems

## 🔄 Retraining Pipeline

### 1. Retraining Orchestration

The `RetrainManager` orchestrates the entire retraining process:

```python
from monitoring_retraining.retrain.retrain_manager import RetrainManager

retrain_manager = RetrainManager(config)
results = retrain_manager.execute_retraining()
```

**Retraining Steps:**
1. **Data Sampling**: Select training windows and create splits
2. **Model Training**: Train multiple architectures in parallel
3. **Validation**: Run comprehensive validation suite
4. **Promotion**: Promote best candidate to production

### 2. Data Sampling

Intelligent data sampling for retraining:

```python
from monitoring_retraining.retrain.data_sampler import DataSampler

sampler = DataSampler(config)
train_data, val_data, test_data = sampler.sample_data(
    start_date='2023-01-01',
    end_date='2023-12-31'
)
```

**Sampling Features:**
- **Chronological Splits**: Maintains temporal order
- **Balanced Sampling**: Ensures representative data
- **Outlier Handling**: Removes or handles outliers
- **Feature Engineering**: Applies consistent preprocessing

### 3. Validation Suite

Comprehensive model validation:

```python
from monitoring_retraining.retrain.validation_suite import ValidationSuite

validator = ValidationSuite(config)
validation_results = validator.validate_candidate(
    model_path="/models/candidate",
    test_data_path="/data/test"
)
```

**Validation Tests:**
- **Numeric Metrics**: RMSE, MAPE, MAE, R²
- **Statistical Tests**: t-test, Wilcoxon, Mann-Whitney
- **Economic Tests**: Sharpe Ratio, Max Drawdown, Profit Factor
- **Robustness Tests**: Cross-validation, Bootstrap

## 🗄️ Model Registry

### 1. Model Versioning

Track and manage model versions:

```python
from monitoring_retraining.registry.model_registry_integration import ModelRegistryIntegration

registry = ModelRegistryIntegration(config)
version = registry.register_candidate(
    model_path="/models/candidate",
    metadata={"training_date": "2023-12-01"}
)
```

**Registry Features:**
- **Version Control**: Semantic versioning for models
- **Metadata Tracking**: Training parameters, performance metrics
- **Lineage**: Track data and code used for training
- **Comparison**: Compare model performance across versions

### 2. Model Promotion

Safe model promotion with validation:

```python
promotion_results = registry.promote_candidate(
    candidate_id="v1.2.3",
    validation_metrics=validation_results
)
```

**Promotion Criteria:**
- **Performance Thresholds**: Minimum validation scores
- **Statistical Significance**: Significant improvement over baseline
- **Stability Tests**: Consistent performance across test sets
- **Business Impact**: Positive impact on business metrics

## 🔧 Configuration

### Key Configuration Parameters

```yaml
# Drift Detection Thresholds
drift_detection:
  psi_threshold: 0.1          # PSI threshold for drift
  retrain_threshold: 0.15     # Threshold to trigger retraining
  validation_threshold: 0.05  # Model validation threshold

# Alerting Configuration
alerting:
  slack:
    webhook_url: "https://hooks.slack.com/services/..."
    channel: "#mlops-alerts"
  email:
    recipients: ["mlops-team@company.com"]

# Retraining Schedule
retraining:
  schedule: "0 2 * * 1"       # Monday 2 AM
  architectures: ["lstm", "transformer"]
  validation_timeout_minutes: 60
```

### Environment-Specific Overrides

```yaml
environments:
  development:
    drift_threshold: 0.2      # More lenient for dev
    alerting:
      slack:
        enabled: false        # Disable alerts in dev
  
  production:
    drift_threshold: 0.1      # Strict for production
    security:
      api_auth:
        enabled: true         # Enable auth in production
```

## 📈 Monitoring Dashboards

### Grafana Dashboards

Pre-configured dashboards for:

1. **Model Performance Dashboard**
   - RMSE, MAPE trends over time
   - Directional accuracy metrics
   - Sharpe ratio and risk metrics

2. **System Health Dashboard**
   - API latency and throughput
   - Error rates and availability
   - Resource utilization

3. **Drift Detection Dashboard**
   - PSI scores by feature
   - Drift detection alerts
   - Data quality metrics

4. **Retraining Pipeline Dashboard**
   - Training progress and status
   - Validation results
   - Model promotion history

### Prometheus Metrics

Key metrics exposed for monitoring:

```
# Model Performance
model_rmse{model_version="v1.2.3"}
model_mape{model_version="v1.2.3"}
model_directional_accuracy{model_version="v1.2.3"}

# System Metrics
api_request_duration_seconds
api_requests_total{status="success|error"}
model_inference_duration_seconds

# Drift Detection
drift_psi_score{feature="rsi"}
drift_detection_alerts_total{severity="high|medium|low"}

# Retraining
retraining_jobs_total{status="success|failed"}
model_validation_duration_seconds
model_promotion_events_total
```

## 🚨 Alerting and Incident Response

### Alert Severity Levels

1. **Critical**: System down, data corruption
2. **High**: Significant drift, model failure
3. **Medium**: Performance degradation, data quality issues
4. **Low**: Minor issues, informational alerts

### Incident Response Playbook

1. **Drift Detection Alert**
   ```
   1. Acknowledge alert
   2. Check drift details and affected features
   3. Investigate data pipeline
   4. Consider manual retraining if needed
   5. Update monitoring thresholds if appropriate
   ```

2. **Model Performance Degradation**
   ```
   1. Acknowledge alert
   2. Check recent model predictions
   3. Compare with baseline performance
   4. Trigger retraining if degradation > 10%
   5. Monitor validation results
   ```

3. **System Health Issues**
   ```
   1. Check system resources
   2. Review error logs
   3. Scale resources if needed
   4. Restart services if necessary
   5. Update monitoring configuration
   ```

## 🧪 Testing

### Unit Tests

```bash
# Run all tests
python -m pytest tests/ -v

# Run specific test categories
python -m pytest tests/test_drift_detection.py -v
python -m pytest tests/test_retraining.py -v
python -m pytest tests/test_monitoring.py -v
```

### Integration Tests

```bash
# Test end-to-end pipeline
python -m pytest tests/test_integration.py -v

# Test with real data
python -m pytest tests/test_integration.py::test_full_pipeline -v
```

### Load Testing

```bash
# Test API performance
python tests/load_test_api.py --users 100 --duration 300

# Test drift detection performance
python tests/load_test_drift.py --samples 10000
```

## 🔒 Security

### Authentication and Authorization

- **JWT Tokens**: Secure API access
- **Role-based Access**: Admin, read-only, analyst roles
- **API Rate Limiting**: Prevent abuse
- **Audit Logging**: Track all operations

### Data Protection

- **Encryption at Rest**: AES-256 encryption
- **Encryption in Transit**: TLS 1.3
- **Data Anonymization**: PII protection
- **Access Controls**: Principle of least privilege

### Compliance

- **GDPR Compliance**: Data privacy controls
- **SOC 2**: Security and availability controls
- **Audit Trails**: Complete operation logging
- **Data Retention**: Configurable retention policies

## 📚 API Reference

### Monitoring API

```python
# Get current metrics
GET /api/v1/metrics/performance
GET /api/v1/metrics/system
GET /api/v1/metrics/business

# Get drift detection results
GET /api/v1/drift/latest
GET /api/v1/drift/history

# Trigger manual drift check
POST /api/v1/drift/check
```

### Retraining API

```python
# Get retraining status
GET /api/v1/retraining/status
GET /api/v1/retraining/history

# Trigger manual retraining
POST /api/v1/retraining/trigger
POST /api/v1/retraining/validate

# Get validation results
GET /api/v1/validation/{candidate_id}
```

### Model Registry API

```python
# List models
GET /api/v1/models
GET /api/v1/models/{model_id}

# Promote model
POST /api/v1/models/{model_id}/promote
POST /api/v1/models/{model_id}/rollback

# Get model metadata
GET /api/v1/models/{model_id}/metadata
GET /api/v1/models/{model_id}/metrics
```

## 🛠️ Troubleshooting

### Common Issues

1. **Drift Detection False Positives**
   ```
   Solution: Adjust thresholds in monitoring_config.yaml
   - Increase psi_threshold
   - Review feature groups
   - Check data preprocessing
   ```

2. **Retraining Failures**
   ```
   Solution: Check logs and configuration
   - Verify data availability
   - Check resource limits
   - Review validation criteria
   ```

3. **Alert Fatigue**
   ```
   Solution: Tune alerting parameters
   - Increase cooldown periods
   - Adjust severity thresholds
   - Implement alert grouping
   ```

### Debug Mode

Enable debug logging for troubleshooting:

```yaml
logging:
  level: "DEBUG"
  destinations:
    console: true
    file: true
```

### Health Checks

```bash
# Check system health
curl http://localhost:8000/health

# Check drift detection
python -m monitoring_retraining.monitoring.drift_check --health

# Check retraining pipeline
python -m monitoring_retraining.retrain.retrain_manager --health
```

## 📞 Support

### Getting Help

1. **Documentation**: Check this README and inline code documentation
2. **Logs**: Review application logs for error details
3. **Metrics**: Check Prometheus/Grafana for system status
4. **Community**: Join the MLOps community for discussions

### Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request
5. Update documentation

### Roadmap

- [ ] Real-time streaming drift detection
- [ ] Advanced ensemble methods
- [ ] Multi-model comparison
- [ ] Automated hyperparameter tuning
- [ ] Integration with more data sources
- [ ] Advanced explainability features

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Built on top of PyTorch, scikit-learn, and other open-source libraries
- Inspired by MLOps best practices from the community
- Special thanks to contributors and users for feedback and improvements
