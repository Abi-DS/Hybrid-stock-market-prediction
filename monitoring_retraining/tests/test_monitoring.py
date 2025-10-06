"""
Unit tests for monitoring functionality.

Tests cover:
- Metrics collection and export
- Performance monitoring
- Data quality monitoring
- System health checks
- Integration with external monitoring tools
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os
import sys
from datetime import datetime, timedelta

# Add monitoring_retraining to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from monitoring.metrics_collector import MetricsCollector
from ingestion.predictor_logger import PredictorLogger
from ingestion.prediction_sink import PredictionSink


class TestMetricsCollector:
    """Test cases for MetricsCollector class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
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
            'data_path': '/tmp/test_data',
            'model_path': '/tmp/test_models'
        }
    
    @pytest.fixture
    def metrics_collector(self, config):
        """Create MetricsCollector instance."""
        return MetricsCollector(config)
    
    @pytest.fixture
    def sample_metrics_data(self):
        """Create sample metrics data for testing."""
        return {
            'timestamp': datetime.now(),
            'model_version': 'v1.2.3',
            'rmse': 0.1,
            'mape': 0.05,
            'directional_accuracy': 0.85,
            'inference_latency_ms': 150,
            'throughput_rps': 50,
            'error_rate': 0.02,
            'availability': 0.995
        }
    
    def test_collect_performance_metrics(self, metrics_collector, sample_metrics_data):
        """Test performance metrics collection."""
        # Mock data source
        with patch.object(metrics_collector, '_load_metrics_data') as mock_load:
            mock_load.return_value = pd.DataFrame([sample_metrics_data])
            
            metrics = metrics_collector.collect_performance_metrics(days=7)
            
            assert isinstance(metrics, dict)
            assert 'rmse_trend' in metrics
            assert 'mape_trend' in metrics
            assert 'directional_accuracy_trend' in metrics
            assert 'inference_latency_trend' in metrics
            assert 'throughput_trend' in metrics
            assert 'error_rate_trend' in metrics
            assert 'availability_trend' in metrics
    
    def test_collect_system_metrics(self, metrics_collector):
        """Test system metrics collection."""
        # Mock system metrics
        with patch('psutil.cpu_percent', return_value=45.0):
            with patch('psutil.virtual_memory') as mock_memory:
                mock_memory.return_value.percent = 60.0
                
                with patch('psutil.disk_usage') as mock_disk:
                    mock_disk.return_value.percent = 30.0
                    
                    system_metrics = metrics_collector.collect_system_metrics()
                    
                    assert isinstance(system_metrics, dict)
                    assert 'cpu_usage' in system_metrics
                    assert 'memory_usage' in system_metrics
                    assert 'disk_usage' in system_metrics
    
    def test_collect_business_metrics(self, metrics_collector):
        """Test business metrics collection."""
        # Mock business metrics data
        business_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-12-01', periods=7, freq='D'),
            'pnl': np.random.uniform(-1000, 1000, 7),
            'sharpe_ratio': np.random.uniform(0.5, 2.0, 7),
            'max_drawdown': np.random.uniform(0.01, 0.1, 7),
            'win_rate': np.random.uniform(0.4, 0.7, 7)
        })
        
        with patch.object(metrics_collector, '_load_business_data') as mock_load:
            mock_load.return_value = business_data
            
            business_metrics = metrics_collector.collect_business_metrics(days=7)
            
            assert isinstance(business_metrics, dict)
            assert 'pnl_trend' in business_metrics
            assert 'sharpe_ratio_trend' in business_metrics
            assert 'max_drawdown_trend' in business_metrics
            assert 'win_rate_trend' in business_metrics
    
    def test_check_data_freshness(self, metrics_collector):
        """Test data freshness check."""
        # Mock data with recent timestamp
        recent_data = pd.DataFrame({
            'timestamp': [datetime.now() - timedelta(hours=1)]
        })
        
        with patch.object(metrics_collector, '_load_latest_data') as mock_load:
            mock_load.return_value = recent_data
            
            freshness = metrics_collector.check_data_freshness()
            
            assert isinstance(freshness, dict)
            assert 'status' in freshness
            assert 'last_update' in freshness
            assert 'age_hours' in freshness
    
    def test_check_data_quality(self, metrics_collector):
        """Test data quality check."""
        # Mock data quality metrics
        quality_data = pd.DataFrame({
            'completeness': 0.98,
            'accuracy': 0.95,
            'consistency': 0.97,
            'validity': 0.96
        })
        
        with patch.object(metrics_collector, '_calculate_quality_metrics') as mock_calc:
            mock_calc.return_value = quality_data
            
            quality = metrics_collector.check_data_quality()
            
            assert isinstance(quality, dict)
            assert 'status' in quality
            assert 'completeness' in quality
            assert 'accuracy' in quality
            assert 'consistency' in quality
            assert 'validity' in quality
    
    def test_check_prediction_volume(self, metrics_collector):
        """Test prediction volume check."""
        # Mock prediction volume data
        volume_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-12-01', periods=24, freq='H'),
            'prediction_count': np.random.uniform(100, 1000, 24)
        })
        
        with patch.object(metrics_collector, '_load_prediction_volume') as mock_load:
            mock_load.return_value = volume_data
            
            volume = metrics_collector.check_prediction_volume()
            
            assert isinstance(volume, dict)
            assert 'status' in volume
            assert 'total_predictions' in volume
            assert 'avg_predictions_per_hour' in volume
            assert 'volume_trend' in volume
    
    def test_export_prometheus_metrics(self, metrics_collector, sample_metrics_data):
        """Test Prometheus metrics export."""
        with patch.object(metrics_collector, '_generate_prometheus_metrics') as mock_gen:
            mock_gen.return_value = "model_rmse 0.1\nmodel_mape 0.05"
            
            with patch('builtins.open', mock_open()) as mock_file:
                metrics_collector.export_prometheus_metrics(sample_metrics_data)
                
                mock_file.assert_called_once()
                mock_gen.assert_called_once_with(sample_metrics_data)
    
    def test_metrics_collection_performance(self, metrics_collector):
        """Test metrics collection performance."""
        import time
        
        start_time = time.time()
        
        # Mock all external calls
        with patch.object(metrics_collector, '_load_metrics_data'):
            with patch.object(metrics_collector, '_load_business_data'):
                with patch.object(metrics_collector, '_load_latest_data'):
                    with patch.object(metrics_collector, '_calculate_quality_metrics'):
                        with patch.object(metrics_collector, '_load_prediction_volume'):
                            
                            metrics_collector.collect_all_metrics()
        
        end_time = time.time()
        execution_time = end_time - start_time
        
        # Should complete within reasonable time
        assert execution_time < 5  # 5 seconds


class TestPredictorLogger:
    """Test cases for PredictorLogger class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                'destinations': {
                    'console': True,
                    'file': True
                }
            },
            'log_path': '/tmp/test_logs'
        }
    
    @pytest.fixture
    def logger(self, config):
        """Create PredictorLogger instance."""
        return PredictorLogger(config)
    
    @pytest.fixture
    def sample_request(self):
        """Create sample prediction request."""
        return {
            'request_id': 'req_123',
            'timestamp': datetime.now(),
            'model_version': 'v1.2.3',
            'features': {
                'open': 100.0,
                'high': 105.0,
                'low': 95.0,
                'close': 102.0,
                'volume': 1000000
            },
            'prediction': 103.5,
            'confidence': 0.85,
            'latency_ms': 150
        }
    
    def test_log_prediction_request(self, logger, sample_request):
        """Test prediction request logging."""
        with patch.object(logger, '_write_to_sink') as mock_write:
            logger.log_prediction_request(sample_request)
            
            mock_write.assert_called_once()
            call_args = mock_write.call_args[0][0]
            assert call_args['request_id'] == 'req_123'
            assert call_args['prediction'] == 103.5
            assert call_args['confidence'] == 0.85
    
    def test_log_ground_truth(self, logger):
        """Test ground truth logging."""
        ground_truth = {
            'request_id': 'req_123',
            'timestamp': datetime.now(),
            'actual_value': 104.0,
            'prediction_error': 0.5,
            'absolute_error': 0.5,
            'relative_error': 0.0048
        }
        
        with patch.object(logger, '_write_to_sink') as mock_write:
            logger.log_ground_truth(ground_truth)
            
            mock_write.assert_called_once()
            call_args = mock_write.call_args[0][0]
            assert call_args['request_id'] == 'req_123'
            assert call_args['actual_value'] == 104.0
    
    def test_log_model_performance(self, logger):
        """Test model performance logging."""
        performance_metrics = {
            'model_version': 'v1.2.3',
            'timestamp': datetime.now(),
            'rmse': 0.1,
            'mape': 0.05,
            'directional_accuracy': 0.85,
            'sharpe_ratio': 1.2
        }
        
        with patch.object(logger, '_write_to_sink') as mock_write:
            logger.log_model_performance(performance_metrics)
            
            mock_write.assert_called_once()
            call_args = mock_write.call_args[0][0]
            assert call_args['model_version'] == 'v1.2.3'
            assert call_args['rmse'] == 0.1
    
    def test_log_system_event(self, logger):
        """Test system event logging."""
        system_event = {
            'event_type': 'model_loaded',
            'timestamp': datetime.now(),
            'model_version': 'v1.2.3',
            'load_time_ms': 500,
            'memory_usage_mb': 1024
        }
        
        with patch.object(logger, '_write_to_sink') as mock_write:
            logger.log_system_event(system_event)
            
            mock_write.assert_called_once()
            call_args = mock_write.call_args[0][0]
            assert call_args['event_type'] == 'model_loaded'
            assert call_args['model_version'] == 'v1.2.3'
    
    def test_log_error(self, logger):
        """Test error logging."""
        error_event = {
            'error_type': 'prediction_error',
            'timestamp': datetime.now(),
            'request_id': 'req_123',
            'error_message': 'Model prediction failed',
            'stack_trace': 'Traceback (most recent call last)...'
        }
        
        with patch.object(logger, '_write_to_sink') as mock_write:
            logger.log_error(error_event)
            
            mock_write.assert_called_once()
            call_args = mock_write.call_args[0][0]
            assert call_args['error_type'] == 'prediction_error'
            assert call_args['error_message'] == 'Model prediction failed'
    
    def test_get_recent_logs(self, logger):
        """Test recent logs retrieval."""
        # Mock log data
        log_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-12-01', periods=100, freq='H'),
            'request_id': [f'req_{i}' for i in range(100)],
            'prediction': np.random.uniform(90, 110, 100)
        })
        
        with patch.object(logger, '_load_logs') as mock_load:
            mock_load.return_value = log_data
            
            recent_logs = logger.get_recent_logs(days=7)
            
            assert isinstance(recent_logs, pd.DataFrame)
            assert len(recent_logs) <= 100
    
    def test_export_logs_for_retraining(self, logger):
        """Test logs export for retraining."""
        # Mock log data
        log_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-12-01', periods=1000, freq='H'),
            'request_id': [f'req_{i}' for i in range(1000)],
            'features': [{'open': 100, 'close': 102} for _ in range(1000)],
            'prediction': np.random.uniform(90, 110, 1000),
            'actual_value': np.random.uniform(90, 110, 1000)
        })
        
        with patch.object(logger, '_load_logs') as mock_load:
            mock_load.return_value = log_data
            
            with patch('pandas.DataFrame.to_csv') as mock_csv:
                logger.export_logs_for_retraining(
                    output_path='/tmp/retraining_data.csv',
                    days=30
                )
                
                mock_csv.assert_called_once()


class TestPredictionSink:
    """Test cases for PredictionSink class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'sink': {
                'type': 'parquet',  # Options: parquet, csv, postgres
                'path': '/tmp/test_sink',
                'partition_by': 'date',
                'compression': 'snappy'
            }
        }
    
    @pytest.fixture
    def sink(self, config):
        """Create PredictionSink instance."""
        return PredictionSink(config)
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            'timestamp': pd.date_range('2023-12-01', periods=100, freq='H'),
            'request_id': [f'req_{i}' for i in range(100)],
            'model_version': ['v1.2.3'] * 100,
            'prediction': np.random.uniform(90, 110, 100),
            'confidence': np.random.uniform(0.7, 0.95, 100),
            'latency_ms': np.random.uniform(50, 200, 100)
        })
    
    def test_write_parquet(self, sink, sample_data):
        """Test writing to Parquet format."""
        with patch('pandas.DataFrame.to_parquet') as mock_parquet:
            sink.write(sample_data)
            
            mock_parquet.assert_called_once()
    
    def test_write_csv(self, sink, sample_data):
        """Test writing to CSV format."""
        # Change sink type to CSV
        sink.config['sink']['type'] = 'csv'
        
        with patch('pandas.DataFrame.to_csv') as mock_csv:
            sink.write(sample_data)
            
            mock_csv.assert_called_once()
    
    def test_write_postgres(self, sink, sample_data):
        """Test writing to PostgreSQL."""
        # Change sink type to PostgreSQL
        sink.config['sink']['type'] = 'postgres'
        sink.config['sink']['connection_string'] = 'postgresql://user:pass@localhost/db'
        
        with patch('pandas.DataFrame.to_sql') as mock_sql:
            sink.write(sample_data)
            
            mock_sql.assert_called_once()
    
    def test_partitioning(self, sink, sample_data):
        """Test data partitioning."""
        with patch('pandas.DataFrame.to_parquet') as mock_parquet:
            sink.write(sample_data, partition_by='date')
            
            # Check if partitioning was applied
            call_args = mock_parquet.call_args
            assert 'partition_cols' in call_args[1]
    
    def test_compression(self, sink, sample_data):
        """Test data compression."""
        with patch('pandas.DataFrame.to_parquet') as mock_parquet:
            sink.write(sample_data)
            
            # Check if compression was applied
            call_args = mock_parquet.call_args
            assert call_args[1]['compression'] == 'snappy'
    
    def test_append_mode(self, sink, sample_data):
        """Test append mode writing."""
        with patch('pandas.DataFrame.to_parquet') as mock_parquet:
            sink.write(sample_data, mode='append')
            
            # Check if append mode was used
            call_args = mock_parquet.call_args
            assert call_args[1]['mode'] == 'append'
    
    def test_error_handling(self, sink, sample_data):
        """Test error handling in write operations."""
        with patch('pandas.DataFrame.to_parquet', side_effect=Exception("Write failed")):
            with pytest.raises(Exception):
                sink.write(sample_data)
    
    def test_data_validation(self, sink):
        """Test data validation before writing."""
        # Test with invalid data
        invalid_data = pd.DataFrame({
            'timestamp': ['invalid_date'] * 10,
            'request_id': [None] * 10
        })
        
        with pytest.raises(ValueError):
            sink.write(invalid_data)


class TestMonitoringIntegration:
    """Integration tests for monitoring pipeline."""
    
    def test_end_to_end_monitoring(self):
        """Test complete monitoring pipeline."""
        # This would test the full pipeline from metrics collection
        # to alert generation
        pass
    
    def test_monitoring_with_real_data(self):
        """Test monitoring with real stock market data."""
        # This would test with actual stock market data
        # to ensure realistic performance
        pass
    
    def test_monitoring_performance_benchmarks(self):
        """Test monitoring performance benchmarks."""
        # This would establish performance benchmarks
        # for different data volumes and monitoring frequencies
        pass
    
    def test_prometheus_integration(self):
        """Test Prometheus metrics integration."""
        # This would test the integration with Prometheus
        # for metrics collection and alerting
        pass
    
    def test_grafana_integration(self):
        """Test Grafana dashboard integration."""
        # This would test the integration with Grafana
        # for visualization and alerting
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
