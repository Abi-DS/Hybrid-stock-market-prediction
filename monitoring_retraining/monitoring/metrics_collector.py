"""
Metrics Collector - Collects and exposes Prometheus metrics.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from prometheus_client import Counter, Gauge, Histogram, start_http_server

logger = logging.getLogger(__name__)


class MetricsCollector:
    """Collects and exposes Prometheus metrics for monitoring."""
    
    def __init__(self, job_name: str = "stock_forecasting", port: int = 8001):
        self.job_name = job_name
        self.port = port
        
        # Request metrics
        self.requests_total = Counter(
            'api_requests_total',
            'Total API requests',
            ['method', 'endpoint', 'status']
        )
        
        self.request_duration = Histogram(
            'api_request_duration_seconds',
            'API request duration',
            ['method', 'endpoint']
        )
        
        # Prediction metrics
        self.predictions_total = Counter(
            'predictions_total',
            'Total predictions made',
            ['model', 'version', 'symbol']
        )
        
        self.prediction_duration = Histogram(
            'prediction_duration_seconds',
            'Prediction duration',
            ['model', 'version']
        )
        
        self.prediction_errors = Counter(
            'prediction_errors_total',
            'Total prediction errors',
            ['model', 'version', 'error_type']
        )
        
        # Model metrics
        self.model_memory_usage = Gauge(
            'model_memory_usage_bytes',
            'Model memory usage in bytes',
            ['model', 'version']
        )
        
        self.model_requests = Counter(
            'model_requests_total',
            'Total requests per model version',
            ['model', 'version']
        )
        
        # Drift metrics
        self.drift_detected = Counter(
            'drift_detected_total',
            'Total drift detections',
            ['drift_type', 'feature', 'severity']
        )
        
        self.psi_scores = Gauge(
            'psi_scores',
            'Population Stability Index scores',
            ['feature']
        )
        
        self.ks_pvalues = Gauge(
            'ks_pvalues',
            'Kolmogorov-Smirnov test p-values',
            ['feature']
        )
        
        # Performance metrics
        self.rolling_rmse = Gauge(
            'rolling_rmse',
            'Rolling RMSE over time',
            ['model', 'version', 'window_days']
        )
        
        self.directional_accuracy = Gauge(
            'directional_accuracy',
            'Directional accuracy percentage',
            ['model', 'version', 'window_days']
        )
        
        # Business metrics
        self.prediction_volume = Gauge(
            'prediction_volume_daily',
            'Daily prediction volume',
            ['symbol']
        )
        
        self.missing_ground_truth = Counter(
            'missing_ground_truth_total',
            'Total missing ground truth entries',
            ['model', 'version']
        )
        
        # Start metrics server
        try:
            start_http_server(self.port)
            logger.info(f"Started Prometheus metrics server on port {self.port}")
        except Exception as e:
            logger.warning(f"Failed to start metrics server: {e}")
    
    def observe_request(
        self,
        method: str,
        endpoint: str,
        status: str,
        duration: float,
        **kwargs
    ) -> None:
        """Observe API request metrics."""
        self.requests_total.labels(
            method=method,
            endpoint=endpoint,
            status=status
        ).inc()
        
        self.request_duration.labels(
            method=method,
            endpoint=endpoint
        ).observe(duration)
    
    def observe_prediction(
        self,
        model: str,
        version: str,
        symbol: str,
        duration: float,
        error: Optional[str] = None,
        **kwargs
    ) -> None:
        """Observe prediction metrics."""
        if error:
            self.prediction_errors.labels(
                model=model,
                version=version,
                error_type=error
            ).inc()
        else:
            self.predictions_total.labels(
                model=model,
                version=version,
                symbol=symbol
            ).inc()
            
            self.prediction_duration.labels(
                model=model,
                version=version
            ).observe(duration)
        
        self.model_requests.labels(
            model=model,
            version=version
        ).inc()
    
    def observe_model_memory(self, model: str, version: str, memory_bytes: int) -> None:
        """Observe model memory usage."""
        self.model_memory_usage.labels(
            model=model,
            version=version
        ).set(memory_bytes)
    
    def observe_drift(
        self,
        drift_type: str,
        feature: str,
        severity: str,
        psi_score: Optional[float] = None,
        ks_pvalue: Optional[float] = None
    ) -> None:
        """Observe drift detection metrics."""
        self.drift_detected.labels(
            drift_type=drift_type,
            feature=feature,
            severity=severity
        ).inc()
        
        if psi_score is not None:
            self.psi_scores.labels(feature=feature).set(psi_score)
        
        if ks_pvalue is not None:
            self.ks_pvalues.labels(feature=feature).set(ks_pvalue)
    
    def observe_performance(
        self,
        model: str,
        version: str,
        rmse: float,
        directional_accuracy: float,
        window_days: int = 7
    ) -> None:
        """Observe model performance metrics."""
        self.rolling_rmse.labels(
            model=model,
            version=version,
            window_days=window_days
        ).set(rmse)
        
        self.directional_accuracy.labels(
            model=model,
            version=version,
            window_days=window_days
        ).set(directional_accuracy)
    
    def observe_prediction_volume(self, symbol: str, count: int) -> None:
        """Observe daily prediction volume."""
        self.prediction_volume.labels(symbol=symbol).set(count)
    
    def observe_missing_ground_truth(self, model: str, version: str) -> None:
        """Observe missing ground truth entries."""
        self.missing_ground_truth.labels(
            model=model,
            version=version
        ).inc()
    
    def compute_business_kpis(self, logs_df, window_days: int = 7) -> Dict[str, Any]:
        """Compute business KPIs from prediction logs."""
        if logs_df.empty:
            return {}
        
        # Filter to recent window
        recent_logs = logs_df.tail(window_days * 24)  # Assuming hourly data
        
        kpis = {}
        
        # Rolling RMSE
        if 'ground_truth' in recent_logs.columns and 'prediction' in recent_logs.columns:
            complete_logs = recent_logs.dropna(subset=['ground_truth', 'prediction'])
            if not complete_logs.empty:
                mse = ((complete_logs['prediction'] - complete_logs['ground_truth']) ** 2).mean()
                kpis['rolling_rmse'] = mse ** 0.5
        
        # Directional accuracy
        if 'ground_truth' in recent_logs.columns and 'prediction' in recent_logs.columns:
            complete_logs = recent_logs.dropna(subset=['ground_truth', 'prediction'])
            if not complete_logs.empty:
                # Calculate direction for actual and predicted
                actual_direction = (complete_logs['ground_truth'].diff() > 0).astype(int)
                pred_direction = (complete_logs['prediction'].diff() > 0).astype(int)
                
                # Remove first row (NaN from diff)
                actual_direction = actual_direction.iloc[1:]
                pred_direction = pred_direction.iloc[1:]
                
                if len(actual_direction) > 0:
                    directional_accuracy = (actual_direction == pred_direction).mean()
                    kpis['directional_accuracy'] = directional_accuracy
        
        # Prediction volume
        kpis['prediction_volume'] = len(recent_logs)
        
        # Missing ground truth rate
        if 'has_ground_truth' in recent_logs.columns:
            missing_rate = 1 - recent_logs['has_ground_truth'].mean()
            kpis['missing_ground_truth_rate'] = missing_rate
        
        return kpis
    
    def push_to_pushgateway(
        self,
        pushgateway_url: str,
        job: str,
        instance: str = "default"
    ) -> None:
        """Push metrics to Prometheus Pushgateway."""
        try:
            from prometheus_client import CollectorRegistry, push_to_gateway
            
            registry = CollectorRegistry()
            
            # Register all metrics
            registry.register(self.requests_total)
            registry.register(self.request_duration)
            registry.register(self.predictions_total)
            registry.register(self.prediction_duration)
            registry.register(self.prediction_errors)
            registry.register(self.model_memory_usage)
            registry.register(self.model_requests)
            registry.register(self.drift_detected)
            registry.register(self.psi_scores)
            registry.register(self.ks_pvalues)
            registry.register(self.rolling_rmse)
            registry.register(self.directional_accuracy)
            registry.register(self.prediction_volume)
            registry.register(self.missing_ground_truth)
            
            push_to_gateway(
                pushgateway_url,
                job=job,
                registry=registry,
                handler=instance
            )
            
            logger.info(f"Pushed metrics to Pushgateway at {pushgateway_url}")
            
        except ImportError:
            logger.error("prometheus_client not available for Pushgateway")
        except Exception as e:
            logger.error(f"Failed to push metrics to Pushgateway: {e}")


class DashboardExporter:
    """Exports metrics for Grafana dashboards."""
    
    def __init__(self, metrics_collector: MetricsCollector):
        self.metrics = metrics_collector
    
    def export_grafana_panels(self, output_file: str) -> None:
        """Export Grafana panel configuration."""
        panels = {
            "api_performance": {
                "title": "API Performance",
                "targets": [
                    {
                        "expr": "rate(api_requests_total[5m])",
                        "legendFormat": "{{method}} {{endpoint}}"
                    },
                    {
                        "expr": "histogram_quantile(0.95, rate(api_request_duration_seconds_bucket[5m]))",
                        "legendFormat": "95th percentile latency"
                    }
                ]
            },
            "prediction_metrics": {
                "title": "Prediction Metrics",
                "targets": [
                    {
                        "expr": "rate(predictions_total[5m])",
                        "legendFormat": "{{model}} {{version}}"
                    },
                    {
                        "expr": "rate(prediction_errors_total[5m])",
                        "legendFormat": "{{model}} {{error_type}}"
                    }
                ]
            },
            "drift_detection": {
                "title": "Drift Detection",
                "targets": [
                    {
                        "expr": "psi_scores",
                        "legendFormat": "PSI - {{feature}}"
                    },
                    {
                        "expr": "ks_pvalues",
                        "legendFormat": "KS p-value - {{feature}}"
                    }
                ]
            },
            "model_performance": {
                "title": "Model Performance",
                "targets": [
                    {
                        "expr": "rolling_rmse",
                        "legendFormat": "RMSE - {{model}} ({{window_days}}d)"
                    },
                    {
                        "expr": "directional_accuracy",
                        "legendFormat": "Dir. Acc. - {{model}} ({{window_days}}d)"
                    }
                ]
            }
        }
        
        import json
        with open(output_file, 'w') as f:
            json.dump(panels, f, indent=2)
        
        logger.info(f"Exported Grafana panels to {output_file}")
    
    def generate_alert_rules(self, output_file: str) -> None:
        """Generate Prometheus alert rules."""
        rules = {
            "groups": [
                {
                    "name": "stock_forecasting_alerts",
                    "rules": [
                        {
                            "alert": "HighErrorRate",
                            "expr": "rate(prediction_errors_total[5m]) > 0.05",
                            "for": "2m",
                            "labels": {
                                "severity": "warning"
                            },
                            "annotations": {
                                "summary": "High prediction error rate detected",
                                "description": "Prediction error rate is above 5% for 2 minutes"
                            }
                        },
                        {
                            "alert": "HighLatency",
                            "expr": "histogram_quantile(0.95, rate(api_request_duration_seconds_bucket[5m])) > 1.0",
                            "for": "2m",
                            "labels": {
                                "severity": "warning"
                            },
                            "annotations": {
                                "summary": "High API latency detected",
                                "description": "95th percentile latency is above 1 second"
                            }
                        },
                        {
                            "alert": "DataDriftDetected",
                            "expr": "increase(drift_detected_total[1h]) > 5",
                            "for": "0m",
                            "labels": {
                                "severity": "critical"
                            },
                            "annotations": {
                                "summary": "Data drift detected",
                                "description": "More than 5 drift detections in the last hour"
                            }
                        },
                        {
                            "alert": "ModelPerformanceDegradation",
                            "expr": "rolling_rmse > 0.1",
                            "for": "5m",
                            "labels": {
                                "severity": "warning"
                            },
                            "annotations": {
                                "summary": "Model performance degradation",
                                "description": "Rolling RMSE is above threshold"
                            }
                        }
                    ]
                }
            ]
        }
        
        import yaml
        with open(output_file, 'w') as f:
            yaml.dump(rules, f, default_flow_style=False)
        
        logger.info(f"Generated alert rules to {output_file}")


