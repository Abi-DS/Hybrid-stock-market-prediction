"""
Structured Logging for Stock Market Forecasting API

This module provides structured logging capabilities with JSON formatting
for better observability and monitoring integration.
"""

import logging
import json
import sys
from typing import Dict, Any, Optional
from datetime import datetime
from pathlib import Path
import traceback


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def __init__(self, service_name: str = "stock-forecasting-api"):
        """Initialize JSON formatter."""
        super().__init__()
        self.service_name = service_name
    
    def format(self, record: logging.LogRecord) -> str:
        """Format log record as JSON."""
        log_entry = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "service": self.service_name,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "thread": record.thread,
            "process": record.process
        }
        
        # Add exception info if present
        if record.exc_info:
            log_entry["exception"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]) if record.exc_info[1] else None,
                "traceback": traceback.format_exception(*record.exc_info)
            }
        
        # Add extra fields from record
        for key, value in record.__dict__.items():
            if key not in [
                'name', 'msg', 'args', 'levelname', 'levelno', 'pathname',
                'filename', 'module', 'lineno', 'funcName', 'created',
                'msecs', 'relativeCreated', 'thread', 'threadName',
                'processName', 'process', 'getMessage', 'exc_info',
                'exc_text', 'stack_info'
            ]:
                log_entry[key] = value
        
        return json.dumps(log_entry, default=str)


class ContextualLogger:
    """Logger with contextual information."""
    
    def __init__(self, name: str, context: Dict[str, Any] = None):
        """Initialize contextual logger."""
        self.logger = logging.getLogger(name)
        self.context = context or {}
    
    def _add_context(self, extra: Dict[str, Any] = None) -> Dict[str, Any]:
        """Add context to log record."""
        log_context = self.context.copy()
        if extra:
            log_context.update(extra)
        return log_context
    
    def debug(self, message: str, **kwargs):
        """Log debug message."""
        self.logger.debug(message, extra=self._add_context(kwargs))
    
    def info(self, message: str, **kwargs):
        """Log info message."""
        self.logger.info(message, extra=self._add_context(kwargs))
    
    def warning(self, message: str, **kwargs):
        """Log warning message."""
        self.logger.warning(message, extra=self._add_context(kwargs))
    
    def error(self, message: str, **kwargs):
        """Log error message."""
        self.logger.error(message, extra=self._add_context(kwargs))
    
    def critical(self, message: str, **kwargs):
        """Log critical message."""
        self.logger.critical(message, extra=self._add_context(kwargs))
    
    def exception(self, message: str, **kwargs):
        """Log exception with traceback."""
        self.logger.exception(message, extra=self._add_context(kwargs))


def setup_logging(
    level: str = "INFO",
    service_name: str = "stock-forecasting-api",
    log_file: Optional[str] = None,
    console_output: bool = True
) -> logging.Logger:
    """Setup structured logging configuration."""
    
    # Create root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Clear existing handlers
    root_logger.handlers.clear()
    
    # Create JSON formatter
    json_formatter = JSONFormatter(service_name)
    
    # Console handler
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(json_formatter)
        root_logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(json_formatter)
        root_logger.addHandler(file_handler)
    
    return root_logger


def get_logger(name: str, context: Dict[str, Any] = None) -> ContextualLogger:
    """Get a contextual logger instance."""
    return ContextualLogger(name, context)


# Request logging middleware
class RequestLogger:
    """Middleware for logging HTTP requests."""
    
    def __init__(self, logger: ContextualLogger):
        """Initialize request logger."""
        self.logger = logger
    
    def log_request(self, request_id: str, method: str, path: str, **kwargs):
        """Log incoming request."""
        self.logger.info(
            "Incoming request",
            request_id=request_id,
            method=method,
            path=path,
            **kwargs
        )
    
    def log_response(self, request_id: str, status_code: int, duration_ms: float, **kwargs):
        """Log response."""
        self.logger.info(
            "Request completed",
            request_id=request_id,
            status_code=status_code,
            duration_ms=duration_ms,
            **kwargs
        )
    
    def log_error(self, request_id: str, error: str, **kwargs):
        """Log request error."""
        self.logger.error(
            "Request failed",
            request_id=request_id,
            error=error,
            **kwargs
        )


# Model logging
class ModelLogger:
    """Logger for model-related events."""
    
    def __init__(self, logger: ContextualLogger):
        """Initialize model logger."""
        self.logger = logger
    
    def log_model_load(self, model_name: str, version: str, load_time_ms: float, **kwargs):
        """Log model loading."""
        self.logger.info(
            "Model loaded",
            event_type="model_load",
            model_name=model_name,
            model_version=version,
            load_time_ms=load_time_ms,
            **kwargs
        )
    
    def log_model_prediction(
        self,
        model_name: str,
        version: str,
        symbol: str,
        prediction: float,
        confidence: float,
        latency_ms: float,
        **kwargs
    ):
        """Log model prediction."""
        self.logger.info(
            "Model prediction",
            event_type="model_prediction",
            model_name=model_name,
            model_version=version,
            symbol=symbol,
            prediction=prediction,
            confidence=confidence,
            latency_ms=latency_ms,
            **kwargs
        )
    
    def log_model_error(self, model_name: str, version: str, error: str, **kwargs):
        """Log model error."""
        self.logger.error(
            "Model error",
            event_type="model_error",
            model_name=model_name,
            model_version=version,
            error=error,
            **kwargs
        )


# Performance logging
class PerformanceLogger:
    """Logger for performance metrics."""
    
    def __init__(self, logger: ContextualLogger):
        """Initialize performance logger."""
        self.logger = logger
    
    def log_metric(self, metric_name: str, value: float, **kwargs):
        """Log performance metric."""
        self.logger.info(
            "Performance metric",
            event_type="performance_metric",
            metric_name=metric_name,
            metric_value=value,
            **kwargs
        )
    
    def log_latency(self, operation: str, latency_ms: float, **kwargs):
        """Log operation latency."""
        self.logger.info(
            "Operation latency",
            event_type="latency",
            operation=operation,
            latency_ms=latency_ms,
            **kwargs
        )
    
    def log_throughput(self, operation: str, requests_per_second: float, **kwargs):
        """Log throughput metric."""
        self.logger.info(
            "Throughput metric",
            event_type="throughput",
            operation=operation,
            requests_per_second=requests_per_second,
            **kwargs
        )


# Example usage
if __name__ == "__main__":
    # Setup logging
    setup_logging(level="INFO", service_name="test-service")
    
    # Get logger
    logger = get_logger(__name__, context={"service": "test"})
    
    # Test logging
    logger.info("Test message", extra_field="test_value")
    logger.error("Test error", error_code=500)
    
    # Test request logging
    request_logger = RequestLogger(logger)
    request_logger.log_request("req-123", "POST", "/predict", user_id="user-456")
    request_logger.log_response("req-123", 200, 150.5)
    
    # Test model logging
    model_logger = ModelLogger(logger)
    model_logger.log_model_load("lstm", "1.0.0", 2500.0)
    model_logger.log_model_prediction("lstm", "1.0.0", "AAPL", 150.25, 0.85, 45.2)
    
    # Test performance logging
    perf_logger = PerformanceLogger(logger)
    perf_logger.log_metric("cpu_usage", 75.5)
    perf_logger.log_latency("prediction", 45.2)
    perf_logger.log_throughput("api", 100.0)
