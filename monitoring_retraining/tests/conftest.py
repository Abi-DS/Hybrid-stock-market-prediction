"""
Pytest configuration and shared fixtures for monitoring and retraining tests.

This module provides common fixtures and configuration for all test modules.
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
from datetime import datetime, timedelta
from unittest.mock import Mock, patch


@pytest.fixture(scope="session")
def test_data_dir():
    """Create temporary directory for test data."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield temp_dir


@pytest.fixture
def sample_stock_data():
    """Create sample stock market data for testing."""
    np.random.seed(42)
    
    # Create time series data
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
    n_samples = len(dates)
    
    # Generate realistic stock data
    base_price = 100
    returns = np.random.normal(0, 0.02, n_samples)  # 2% daily volatility
    prices = [base_price]
    
    for ret in returns[1:]:
        prices.append(prices[-1] * (1 + ret))
    
    data = pd.DataFrame({
        'timestamp': dates,
        'open': prices,
        'high': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
        'low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
        'close': prices,
        'volume': np.random.uniform(1000000, 5000000, n_samples),
        'rsi': np.random.uniform(20, 80, n_samples),
        'macd': np.random.uniform(-2, 2, n_samples),
        'bollinger_upper': [p * 1.02 for p in prices],
        'bollinger_lower': [p * 0.98 for p in prices],
        'adx': np.random.uniform(10, 50, n_samples),
        'aroon_up': np.random.uniform(0, 100, n_samples),
        'aroon_down': np.random.uniform(0, 100, n_samples),
        'target': prices  # For supervised learning
    })
    
    return data


@pytest.fixture
def sample_predictions():
    """Create sample model predictions for testing."""
    np.random.seed(42)
    
    n_predictions = 1000
    actual = np.random.uniform(90, 110, n_predictions)
    predicted = actual + np.random.normal(0, 2, n_predictions)  # Add noise
    
    return pd.DataFrame({
        'timestamp': pd.date_range('2023-12-01', periods=n_predictions, freq='H'),
        'request_id': [f'req_{i}' for i in range(n_predictions)],
        'model_version': ['v1.2.3'] * n_predictions,
        'actual': actual,
        'predicted': predicted,
        'error': predicted - actual,
        'absolute_error': np.abs(predicted - actual),
        'relative_error': np.abs(predicted - actual) / actual,
        'confidence': np.random.uniform(0.7, 0.95, n_predictions),
        'latency_ms': np.random.uniform(50, 200, n_predictions)
    })


@pytest.fixture
def sample_metrics():
    """Create sample performance metrics for testing."""
    return {
        'rmse': 0.1,
        'mape': 0.05,
        'mae': 0.08,
        'r2': 0.85,
        'directional_accuracy': 0.75,
        'sharpe_ratio': 1.2,
        'max_drawdown': 0.05,
        'win_rate': 0.6,
        'profit_factor': 1.5,
        'inference_latency_ms': 150,
        'throughput_rps': 50,
        'error_rate': 0.02,
        'availability': 0.995
    }


@pytest.fixture
def sample_config():
    """Create sample configuration for testing."""
    return {
        'data_path': '/tmp/test_data',
        'model_path': '/tmp/test_models',
        'reference_data_path': '/tmp/test_reference',
        'registry_path': '/tmp/test_registry',
        'log_path': '/tmp/test_logs',
        
        'drift_detection': {
            'psi_threshold': 0.1,
            'ks_threshold': 0.05,
            'adwin_threshold': 0.1,
            'retrain_threshold': 0.15,
            'validation_threshold': 0.05,
            'methods': ['psi', 'ks', 'adwin', 'multivariate', 'outlier']
        },
        
        'alerting': {
            'slack': {
                'webhook_url': 'https://hooks.slack.com/test',
                'channel': '#test-channel',
                'enabled': True
            },
            'email': {
                'smtp_server': 'smtp.test.com',
                'smtp_port': 587,
                'username': 'test@test.com',
                'password': 'test-password',
                'recipients': ['admin@test.com'],
                'enabled': True
            }
        },
        
        'retraining': {
            'schedule': '0 2 * * 1',
            'data_sampling': {
                'train_ratio': 0.7,
                'validation_ratio': 0.15,
                'test_ratio': 0.15,
                'min_samples': 100,
                'max_samples': 10000
            },
            'training': {
                'batch_size': 32,
                'epochs': 10,
                'learning_rate': 0.001,
                'architectures': ['lstm', 'transformer']
            },
            'validation': {
                'timeout_minutes': 30,
                'required_metrics': ['rmse', 'mape', 'directional_accuracy']
            }
        },
        
        'performance_monitoring': {
            'metrics': {
                'collection_interval': 300,
                'retention_days': 30,
                'export_format': 'prometheus'
            },
            'thresholds': {
                'max_inference_latency_ms': 1000,
                'min_throughput_rps': 10,
                'max_error_rate': 0.05,
                'min_availability': 0.99
            }
        },
        
        'logging': {
            'level': 'INFO',
            'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            'destinations': {
                'console': True,
                'file': True
            }
        }
    }


@pytest.fixture
def mock_model():
    """Create mock PyTorch model for testing."""
    model = Mock()
    model.eval.return_value = model
    model.return_value = np.random.uniform(90, 110, 100)
    return model


@pytest.fixture
def mock_data_loader():
    """Create mock data loader for testing."""
    data_loader = Mock()
    data_loader.__iter__.return_value = [
        (np.random.randn(32, 10), np.random.randn(32, 1)) for _ in range(10)
    ]
    return data_loader


@pytest.fixture
def mock_alert_manager():
    """Create mock alert manager for testing."""
    alert_manager = Mock()
    alert_manager.send_alert.return_value = {'status': 'success'}
    return alert_manager


@pytest.fixture
def mock_model_registry():
    """Create mock model registry for testing."""
    registry = Mock()
    registry.register_candidate.return_value = {
        'status': 'success',
        'candidate_id': 'candidate_123',
        'version': 'v1.2.3'
    }
    registry.promote_candidate.return_value = {
        'status': 'success',
        'model_version': 'v1.2.3',
        'promotion_time': datetime.now()
    }
    registry.list_models.return_value = ['v1.0.0', 'v1.1.0', 'v1.2.3']
    return registry


@pytest.fixture
def mock_metrics_collector():
    """Create mock metrics collector for testing."""
    collector = Mock()
    collector.collect_performance_metrics.return_value = {
        'rmse_trend': 0.02,
        'mape_trend': 0.01,
        'directional_accuracy_trend': -0.05
    }
    collector.collect_system_metrics.return_value = {
        'cpu_usage': 45.0,
        'memory_usage': 60.0,
        'disk_usage': 30.0
    }
    collector.collect_business_metrics.return_value = {
        'pnl_trend': 1000,
        'sharpe_ratio_trend': 0.1,
        'max_drawdown_trend': -0.02
    }
    return collector


@pytest.fixture
def mock_drift_detector():
    """Create mock drift detector for testing."""
    detector = Mock()
    detector.detect_drift.return_value = {
        'overall_drift_score': 0.12,
        'feature_drift_scores': {
            'feature1': 0.08,
            'feature2': 0.15
        },
        'needs_retraining': True,
        'drift_details': {
            'psi_score': 0.12,
            'ks_statistic': 0.15,
            'p_value': 0.01
        }
    }
    return detector


@pytest.fixture
def mock_retrain_manager():
    """Create mock retrain manager for testing."""
    manager = Mock()
    manager.should_retrain.return_value = True
    manager.execute_retraining.return_value = {
        'status': 'success',
        'training_results': {'models': ['model1', 'model2']},
        'validation_results': {'best_model': 'model1'},
        'promotion_results': {'model_version': 'v1.2.3'}
    }
    return manager


@pytest.fixture
def mock_validation_suite():
    """Create mock validation suite for testing."""
    validator = Mock()
    validator.validate_candidate.return_value = {
        'status': 'passed',
        'metrics': {
            'rmse': 0.08,
            'mape': 0.04,
            'directional_accuracy': 0.85
        },
        'statistical_tests': {
            't_test': {'p_value': 0.05},
            'wilcoxon': {'p_value': 0.03}
        },
        'economic_tests': {
            'sharpe_ratio': 1.2,
            'max_drawdown': 0.05
        }
    }
    return validator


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
        # Add slow marker to tests that might take longer
        if "performance" in item.name or "benchmark" in item.name:
            item.add_marker(pytest.mark.slow)
        
        # Add integration marker to integration tests
        if "integration" in item.name or "end_to_end" in item.name:
            item.add_marker(pytest.mark.integration)
        
        # Add unit marker to unit tests
        if "test_" in item.name and "integration" not in item.name:
            item.add_marker(pytest.mark.unit)


# Custom pytest fixtures for common test scenarios
@pytest.fixture
def high_drift_scenario(sample_stock_data):
    """Create high drift scenario for testing."""
    # Create reference data
    reference_data = sample_stock_data.copy()
    
    # Create current data with high drift
    current_data = sample_stock_data.copy()
    current_data['close'] = current_data['close'] * 1.5  # 50% price increase
    current_data['volume'] = current_data['volume'] * 2  # 100% volume increase
    
    return reference_data, current_data


@pytest.fixture
def low_drift_scenario(sample_stock_data):
    """Create low drift scenario for testing."""
    # Create reference data
    reference_data = sample_stock_data.copy()
    
    # Create current data with low drift
    current_data = sample_stock_data.copy()
    current_data['close'] = current_data['close'] * 1.02  # 2% price increase
    current_data['volume'] = current_data['volume'] * 1.05  # 5% volume increase
    
    return reference_data, current_data


@pytest.fixture
def performance_degradation_scenario(sample_metrics):
    """Create performance degradation scenario for testing."""
    # Good performance metrics
    good_metrics = sample_metrics.copy()
    
    # Degraded performance metrics
    degraded_metrics = sample_metrics.copy()
    degraded_metrics['rmse'] *= 2  # Double RMSE
    degraded_metrics['mape'] *= 1.5  # 50% increase in MAPE
    degraded_metrics['directional_accuracy'] *= 0.8  # 20% decrease in accuracy
    
    return good_metrics, degraded_metrics


@pytest.fixture
def data_quality_issues_scenario(sample_stock_data):
    """Create data quality issues scenario for testing."""
    # Good quality data
    good_data = sample_stock_data.copy()
    
    # Data with quality issues
    bad_data = sample_stock_data.copy()
    
    # Add missing values
    bad_data.loc[0:10, 'close'] = np.nan
    
    # Add outliers
    bad_data.loc[100:110, 'close'] = 1000  # Extreme outliers
    
    # Add inconsistent data
    bad_data.loc[200:210, 'high'] = bad_data.loc[200:210, 'low'] - 1  # High < Low
    
    return good_data, bad_data
