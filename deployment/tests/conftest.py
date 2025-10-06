"""
Pytest configuration and fixtures for deployment tests.
"""

import pytest
import numpy as np
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch
import asyncio

from ensemble_engine import ModelPrediction, EnsembleConfig
from serving.model_server import ModelMetadata


@pytest.fixture
def sample_predictions():
    """Sample model predictions for testing."""
    return [
        ModelPrediction(
            model_name="lstm",
            model_version="v1.0",
            prediction=100.0,
            confidence=0.8,
            metadata={"test": "data1"}
        ),
        ModelPrediction(
            model_name="transformer",
            model_version="v1.0",
            prediction=110.0,
            confidence=0.9,
            metadata={"test": "data2"}
        ),
        ModelPrediction(
            model_name="cnn_lstm",
            model_version="v1.0",
            prediction=90.0,
            confidence=0.7,
            metadata={"test": "data3"}
        )
    ]


@pytest.fixture
def sample_ensemble_config():
    """Sample ensemble configuration for testing."""
    return EnsembleConfig(
        method="weighted_avg",
        weights={
            "lstm": 0.3,
            "transformer": 0.4,
            "cnn_lstm": 0.2,
            "lightweight_transformer": 0.1
        },
        fallback_method="simple_avg"
    )


@pytest.fixture
def sample_model_metadata():
    """Sample model metadata for testing."""
    return ModelMetadata(
        name="test_model",
        version="v1.0",
        type="lstm",
        path="/path/to/model.pkl",
        input_shape=(1, 10),
        output_shape=(1,),
        metrics={"rmse": 0.1, "mape": 0.05},
        created_at="2024-01-01T00:00:00",
        updated_at="2024-01-01T00:00:00",
        preprocessing_config={"scaler_type": "standard"},
        device="cpu"
    )


@pytest.fixture
def sample_input_data():
    """Sample input data for testing."""
    return np.random.randn(30, 20)  # 30 time steps, 20 features


@pytest.fixture
def temp_dir():
    """Temporary directory for testing."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


@pytest.fixture
def mock_model():
    """Mock PyTorch model for testing."""
    model = Mock()
    model.eval.return_value = None
    model.return_value = Mock()
    return model


@pytest.fixture
def mock_sklearn_model():
    """Mock scikit-learn model for testing."""
    model = Mock()
    model.predict.return_value = np.array([105.0])
    return model


@pytest.fixture
def mock_preprocessor():
    """Mock preprocessor for testing."""
    preprocessor = Mock()
    preprocessor.transform.return_value = np.random.randn(1, 10)
    preprocessor.fit.return_value = None
    return preprocessor


@pytest.fixture
def mock_postprocessor():
    """Mock postprocessor for testing."""
    postprocessor = Mock()
    postprocessor.return_value = 105.0
    return postprocessor


@pytest.fixture
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def sample_config():
    """Sample configuration dictionary for testing."""
    return {
        'api': {
            'host': '0.0.0.0',
            'port': 8000,
            'workers': 4,
            'log_level': 'info'
        },
        'models': {
            'auto_load': True,
            'max_models': 10,
            'device': 'cpu'
        },
        'ensemble': {
            'method': 'simple_avg',
            'weights': {
                'lstm': 0.3,
                'transformer': 0.4,
                'cnn_lstm': 0.2,
                'lightweight_transformer': 0.1
            }
        },
        'preprocessing': {
            'scaler_type': 'standard',
            'window_size': 30,
            'normalize_features': True
        },
        'registry': {
            'db_path': 'test_registry.db',
            'models_dir': 'test_models'
        },
        'metrics': {
            'enabled': True,
            'max_history_size': 1000
        },
        'logging': {
            'level': 'INFO',
            'format': 'json'
        },
        'security': {
            'api_key_enabled': False,
            'rate_limit_enabled': False
        },
        'monitoring': {
            'health_check_interval': 30,
            'readiness_check_interval': 10
        },
        'deployment': {
            'environment': 'test',
            'debug': True
        }
    }


@pytest.fixture
def mock_requests():
    """Mock HTTP requests for testing."""
    with patch('requests.get') as mock_get, \
         patch('requests.post') as mock_post, \
         patch('requests.put') as mock_put, \
         patch('requests.delete') as mock_delete:
        
        # Configure default responses
        mock_get.return_value.status_code = 200
        mock_get.return_value.json.return_value = {"status": "ok"}
        
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"status": "ok"}
        
        mock_put.return_value.status_code = 200
        mock_put.return_value.json.return_value = {"status": "ok"}
        
        mock_delete.return_value.status_code = 200
        mock_delete.return_value.json.return_value = {"status": "ok"}
        
        yield {
            'get': mock_get,
            'post': mock_post,
            'put': mock_put,
            'delete': mock_delete
        }


@pytest.fixture
def mock_database():
    """Mock database connection for testing."""
    with patch('sqlite3.connect') as mock_connect:
        mock_conn = Mock()
        mock_cursor = Mock()
        mock_conn.cursor.return_value = mock_cursor
        mock_connect.return_value = mock_conn
        
        yield {
            'connection': mock_conn,
            'cursor': mock_cursor
        }


@pytest.fixture
def mock_redis():
    """Mock Redis connection for testing."""
    with patch('redis.Redis') as mock_redis_class:
        mock_redis = Mock()
        mock_redis_class.return_value = mock_redis
        
        # Configure default responses
        mock_redis.get.return_value = None
        mock_redis.set.return_value = True
        mock_redis.delete.return_value = True
        mock_redis.exists.return_value = False
        
        yield mock_redis


@pytest.fixture
def mock_prometheus_metrics():
    """Mock Prometheus metrics for testing."""
    with patch('prometheus_client.Counter') as mock_counter, \
         patch('prometheus_client.Histogram') as mock_histogram, \
         patch('prometheus_client.Gauge') as mock_gauge:
        
        # Configure mock metrics
        mock_counter.return_value.labels.return_value.inc.return_value = None
        mock_histogram.return_value.labels.return_value.observe.return_value = None
        mock_gauge.return_value.set.return_value = None
        
        yield {
            'counter': mock_counter,
            'histogram': mock_histogram,
            'gauge': mock_gauge
        }


# Pytest configuration
def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on test names."""
    for item in items:
        # Add slow marker to tests that take longer
        if "performance" in item.name or "load" in item.name:
            item.add_marker(pytest.mark.slow)
        
        # Add integration marker to tests that require external dependencies
        if "integration" in item.name or "api" in item.name:
            item.add_marker(pytest.mark.integration)
        
        # Add unit marker to pure unit tests
        if "unit" in item.name or "test_" in item.name:
            item.add_marker(pytest.mark.unit)

