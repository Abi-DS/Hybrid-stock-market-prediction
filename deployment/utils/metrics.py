"""
Metrics Collection for Stock Market Forecasting API

This module provides Prometheus metrics collection and monitoring
capabilities for the stock market forecasting service.
"""

import time
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from dataclasses import dataclass
import logging

from prometheus_client import (
    Counter, Histogram, Gauge, Summary, Info,
    CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST
)
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PredictionMetrics:
    """Container for prediction metrics."""
    request_id: str
    symbol: str
    model_name: str
    model_version: str
    prediction: float
    confidence: float
    latency_ms: float
    timestamp: datetime
    error: Optional[str] = None


class MetricsCollector:
    """Collects and exposes metrics for the forecasting API."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize metrics collector."""
        self.config = config
        self.registry = CollectorRegistry()
        
        # Initialize metrics
        self._init_metrics()
        
        # Metrics storage for analysis
        self.prediction_history: List[PredictionMetrics] = []
        self.max_history_size = config.get('max_history_size', 10000)
        
    def _init_metrics(self):
        """Initialize Prometheus metrics."""
        
        # Request metrics
        self.requests_total = Counter(
            'api_requests_total',
            'Total number of API requests',
            ['method', 'endpoint', 'status'],
            registry=self.registry
        )
        
        self.request_duration = Histogram(
            'api_request_duration_seconds',
            'Request duration in seconds',
            ['method', 'endpoint'],
            registry=self.registry
        )
        
        # Prediction metrics
        self.predictions_total = Counter(
            'predictions_total',
            'Total number of predictions',
            ['model_name', 'model_version', 'symbol'],
            registry=self.registry
        )
        
        self.prediction_latency = Histogram(
            'prediction_latency_seconds',
            'Prediction latency in seconds',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        self.prediction_confidence = Histogram(
            'prediction_confidence',
            'Prediction confidence scores',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        self.prediction_errors = Counter(
            'prediction_errors_total',
            'Total number of prediction errors',
            ['model_name', 'model_version', 'error_type'],
            registry=self.registry
        )
        
        # Model metrics
        self.model_load_time = Histogram(
            'model_load_time_seconds',
            'Model loading time in seconds',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        self.active_models = Gauge(
            'active_models_total',
            'Number of active models',
            registry=self.registry
        )
        
        self.model_memory_usage = Gauge(
            'model_memory_usage_bytes',
            'Model memory usage in bytes',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        # System metrics
        self.cpu_usage = Gauge(
            'system_cpu_usage_percent',
            'System CPU usage percentage',
            registry=self.registry
        )
        
        self.memory_usage = Gauge(
            'system_memory_usage_bytes',
            'System memory usage in bytes',
            registry=self.registry
        )
        
        self.disk_usage = Gauge(
            'system_disk_usage_bytes',
            'System disk usage in bytes',
            registry=self.registry
        )
        
        # Business metrics
        self.prediction_accuracy = Gauge(
            'prediction_accuracy',
            'Prediction accuracy (when ground truth available)',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        self.prediction_bias = Gauge(
            'prediction_bias',
            'Prediction bias (mean error)',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        self.prediction_variance = Gauge(
            'prediction_variance',
            'Prediction variance',
            ['model_name', 'model_version'],
            registry=self.registry
        )
        
        # Ensemble metrics
        self.ensemble_predictions = Counter(
            'ensemble_predictions_total',
            'Total ensemble predictions',
            ['ensemble_method'],
            registry=self.registry
        )
        
        self.ensemble_agreement = Histogram(
            'ensemble_agreement',
            'Agreement between ensemble models',
            ['ensemble_method'],
            registry=self.registry
        )
        
        # Service info
        self.service_info = Info(
            'service_info',
            'Service information',
            registry=self.registry
        )
        
        # Set service info
        self.service_info.info({
            'name': 'stock-forecasting-api',
            'version': '1.0.0',
            'description': 'Stock Market Forecasting API'
        })
    
    def record_request(self, method: str, endpoint: str, status_code: int, duration: float):
        """Record API request metrics."""
        self.requests_total.labels(
            method=method,
            endpoint=endpoint,
            status=str(status_code)
        ).inc()
        
        self.request_duration.labels(
            method=method,
            endpoint=endpoint
        ).observe(duration)
    
    def record_prediction(
        self,
        model_name: str,
        model_version: str,
        symbol: str,
        prediction: float,
        confidence: float,
        latency_ms: float,
        error: Optional[str] = None
    ):
        """Record prediction metrics."""
        if error:
            self.prediction_errors.labels(
                model_name=model_name,
                model_version=model_version,
                error_type=error
            ).inc()
        else:
            self.predictions_total.labels(
                model_name=model_name,
                model_version=model_version,
                symbol=symbol
            ).inc()
            
            self.prediction_latency.labels(
                model_name=model_name,
                model_version=model_version
            ).observe(latency_ms / 1000.0)
            
            self.prediction_confidence.labels(
                model_name=model_name,
                model_version=model_version
            ).observe(confidence)
        
        # Store in history for analysis
        metrics = PredictionMetrics(
            request_id=f"{model_name}_{int(time.time())}",
            symbol=symbol,
            model_name=model_name,
            model_version=model_version,
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms,
            timestamp=datetime.now(),
            error=error
        )
        
        self._add_to_history(metrics)
    
    def record_model_load(self, model_name: str, model_version: str, load_time_ms: float):
        """Record model loading metrics."""
        self.model_load_time.labels(
            model_name=model_name,
            model_version=model_version
        ).observe(load_time_ms / 1000.0)
    
    def record_model_memory_usage(self, model_name: str, model_version: str, memory_bytes: int):
        """Record model memory usage."""
        self.model_memory_usage.labels(
            model_name=model_name,
            model_version=model_version
        ).set(memory_bytes)
    
    def update_active_models(self, count: int):
        """Update active models count."""
        self.active_models.set(count)
    
    def update_system_metrics(self, cpu_percent: float, memory_bytes: int, disk_bytes: int):
        """Update system metrics."""
        self.cpu_usage.set(cpu_percent)
        self.memory_usage.set(memory_bytes)
        self.disk_usage.set(disk_bytes)
    
    def record_ensemble_prediction(
        self,
        ensemble_method: str,
        predictions: List[float],
        final_prediction: float
    ):
        """Record ensemble prediction metrics."""
        self.ensemble_predictions.labels(
            ensemble_method=ensemble_method
        ).inc()
        
        # Calculate agreement (inverse of variance)
        if len(predictions) > 1:
            agreement = 1.0 / (1.0 + np.var(predictions))
            self.ensemble_agreement.labels(
                ensemble_method=ensemble_method
            ).observe(agreement)
    
    def update_prediction_accuracy(
        self,
        model_name: str,
        model_version: str,
        accuracy: float
    ):
        """Update prediction accuracy metric."""
        self.prediction_accuracy.labels(
            model_name=model_name,
            model_version=model_version
        ).set(accuracy)
    
    def update_prediction_bias(
        self,
        model_name: str,
        model_version: str,
        bias: float
    ):
        """Update prediction bias metric."""
        self.prediction_bias.labels(
            model_name=model_name,
            model_version=model_version
        ).set(bias)
    
    def update_prediction_variance(
        self,
        model_name: str,
        model_version: str,
        variance: float
    ):
        """Update prediction variance metric."""
        self.prediction_variance.labels(
            model_name=model_name,
            model_version=model_version
        ).set(variance)
    
    def _add_to_history(self, metrics: PredictionMetrics):
        """Add metrics to history for analysis."""
        self.prediction_history.append(metrics)
        
        # Trim history if too large
        if len(self.prediction_history) > self.max_history_size:
            self.prediction_history = self.prediction_history[-self.max_history_size:]
    
    async def log_prediction(
        self,
        request_id: str,
        symbol: str,
        prediction: Dict[str, Any],
        latency: float,
        model_type: str
    ):
        """Log prediction for monitoring and analysis."""
        try:
            # Record metrics
            self.record_prediction(
                model_name=model_type,
                model_version=prediction.get('version', 'unknown'),
                symbol=symbol,
                prediction=prediction['pred_close'],
                confidence=prediction.get('confidence', 0.5),
                latency_ms=latency * 1000
            )
            
            # Log to structured logger
            logger.info(
                "Prediction logged",
                request_id=request_id,
                symbol=symbol,
                model_type=model_type,
                prediction=prediction['pred_close'],
                confidence=prediction.get('confidence', 0.5),
                latency_ms=latency * 1000
            )
            
        except Exception as e:
            logger.error(f"Failed to log prediction: {e}")
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of current metrics."""
        return {
            'total_predictions': len(self.prediction_history),
            'recent_predictions': len([
                p for p in self.prediction_history
                if p.timestamp > datetime.now() - timedelta(hours=1)
            ]),
            'average_confidence': np.mean([
                p.confidence for p in self.prediction_history
                if p.error is None
            ]) if self.prediction_history else 0.0,
            'average_latency_ms': np.mean([
                p.latency_ms for p in self.prediction_history
                if p.error is None
            ]) if self.prediction_history else 0.0,
            'error_rate': len([
                p for p in self.prediction_history
                if p.error is not None
            ]) / len(self.prediction_history) if self.prediction_history else 0.0
        }
    
    def get_model_performance(self, model_name: str, hours: int = 24) -> Dict[str, Any]:
        """Get performance metrics for a specific model."""
        cutoff_time = datetime.now() - timedelta(hours=hours)
        model_predictions = [
            p for p in self.prediction_history
            if p.model_name == model_name and p.timestamp > cutoff_time and p.error is None
        ]
        
        if not model_predictions:
            return {
                'predictions_count': 0,
                'average_confidence': 0.0,
                'average_latency_ms': 0.0,
                'confidence_std': 0.0,
                'latency_std': 0.0
            }
        
        confidences = [p.confidence for p in model_predictions]
        latencies = [p.latency_ms for p in model_predictions]
        
        return {
            'predictions_count': len(model_predictions),
            'average_confidence': np.mean(confidences),
            'average_latency_ms': np.mean(latencies),
            'confidence_std': np.std(confidences),
            'latency_std': np.std(latencies),
            'min_confidence': np.min(confidences),
            'max_confidence': np.max(confidences),
            'min_latency_ms': np.min(latencies),
            'max_latency_ms': np.max(latencies)
        }
    
    def generate_metrics(self) -> str:
        """Generate Prometheus metrics in text format."""
        return generate_latest(self.registry).decode('utf-8')
    
    def get_metrics_content_type(self) -> str:
        """Get content type for metrics endpoint."""
        return CONTENT_TYPE_LATEST


# Background metrics collection
class BackgroundMetricsCollector:
    """Background task for collecting system metrics."""
    
    def __init__(self, metrics_collector: MetricsCollector, interval: int = 30):
        """Initialize background collector."""
        self.metrics_collector = metrics_collector
        self.interval = interval
        self.running = False
    
    async def start(self):
        """Start background metrics collection."""
        self.running = True
        logger.info("Starting background metrics collection")
        
        while self.running:
            try:
                await self._collect_system_metrics()
                await asyncio.sleep(self.interval)
            except Exception as e:
                logger.error(f"Error in background metrics collection: {e}")
                await asyncio.sleep(self.interval)
    
    async def stop(self):
        """Stop background metrics collection."""
        self.running = False
        logger.info("Stopped background metrics collection")
    
    async def _collect_system_metrics(self):
        """Collect system metrics."""
        try:
            import psutil
            
            # CPU usage
            cpu_percent = psutil.cpu_percent(interval=1)
            
            # Memory usage
            memory = psutil.virtual_memory()
            memory_bytes = memory.used
            
            # Disk usage
            disk = psutil.disk_usage('/')
            disk_bytes = disk.used
            
            # Update metrics
            self.metrics_collector.update_system_metrics(
                cpu_percent=cpu_percent,
                memory_bytes=memory_bytes,
                disk_bytes=disk_bytes
            )
            
        except ImportError:
            logger.warning("psutil not available, skipping system metrics collection")
        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test_metrics_collector():
        """Test the metrics collector."""
        config = {'max_history_size': 1000}
        collector = MetricsCollector(config)
        
        # Test prediction recording
        collector.record_prediction(
            model_name='lstm',
            model_version='1.0.0',
            symbol='AAPL',
            prediction=150.25,
            confidence=0.85,
            latency_ms=45.2
        )
        
        # Test ensemble recording
        collector.record_ensemble_prediction(
            ensemble_method='weighted_avg',
            predictions=[150.0, 150.5, 150.2],
            final_prediction=150.23
        )
        
        # Get metrics summary
        summary = collector.get_metrics_summary()
        print(f"Metrics summary: {summary}")
        
        # Generate Prometheus metrics
        metrics_text = collector.generate_metrics()
        print("Prometheus metrics:")
        print(metrics_text[:500] + "..." if len(metrics_text) > 500 else metrics_text)
    
    asyncio.run(test_metrics_collector())
