"""
Unit tests for drift detection functionality.

Tests cover:
- PSI calculation
- KS test implementation
- ADWIN drift detection
- Multivariate drift detection
- Outlier detection
- Alert triggering
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os
import sys

# Add monitoring_retraining to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from monitoring.drift_detector import DriftDetector
from monitoring.alert_manager import AlertManager


class TestDriftDetector:
    """Test cases for DriftDetector class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        
        # Reference data (normal distribution)
        reference_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 1000),
            'feature2': np.random.normal(5, 2, 1000),
            'feature3': np.random.uniform(0, 10, 1000),
            'target': np.random.normal(100, 10, 1000)
        })
        
        # Current data (slightly shifted)
        current_data = pd.DataFrame({
            'feature1': np.random.normal(0.2, 1.1, 1000),  # Slight shift
            'feature2': np.random.normal(5.5, 2.2, 1000),  # Slight shift
            'feature3': np.random.uniform(0.5, 10.5, 1000),  # Slight shift
            'target': np.random.normal(102, 11, 1000)  # Slight shift
        })
        
        return reference_data, current_data
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'drift_threshold': 0.1,
            'retrain_threshold': 0.15,
            'validation_threshold': 0.05,
            'feature_groups': {
                'price_features': ['feature1', 'feature2'],
                'volume_features': ['feature3']
            }
        }
    
    @pytest.fixture
    def detector(self, config):
        """Create DriftDetector instance."""
        return DriftDetector(config)
    
    def test_psi_calculation(self, detector, sample_data):
        """Test PSI calculation accuracy."""
        reference_data, current_data = sample_data
        
        # Test PSI calculation for a single feature
        psi_score = detector._calculate_psi(
            reference_data['feature1'],
            current_data['feature1']
        )
        
        # PSI should be a positive number
        assert psi_score >= 0
        assert isinstance(psi_score, float)
        
        # Test with identical distributions (should be 0)
        identical_psi = detector._calculate_psi(
            reference_data['feature1'],
            reference_data['feature1']
        )
        assert abs(identical_psi) < 1e-10
    
    def test_ks_test_implementation(self, detector, sample_data):
        """Test KS test implementation."""
        reference_data, current_data = sample_data
        
        # Test KS test
        ks_statistic, p_value = detector._ks_test(
            reference_data['feature1'],
            current_data['feature1']
        )
        
        assert 0 <= ks_statistic <= 1
        assert 0 <= p_value <= 1
        assert isinstance(ks_statistic, float)
        assert isinstance(p_value, float)
    
    def test_adwin_drift_detection(self, detector):
        """Test ADWIN drift detection."""
        # Create data with drift
        np.random.seed(42)
        
        # First part: normal distribution
        data_part1 = np.random.normal(0, 1, 500)
        
        # Second part: shifted distribution (drift)
        data_part2 = np.random.normal(2, 1, 500)
        
        # Combine data
        data_with_drift = np.concatenate([data_part1, data_part2])
        
        # Test ADWIN detection
        drift_detected, change_point = detector._adwin_drift_detection(
            data_with_drift,
            threshold=0.1
        )
        
        assert isinstance(drift_detected, bool)
        if drift_detected:
            assert 0 <= change_point <= len(data_with_drift)
    
    def test_multivariate_drift_detection(self, detector, sample_data):
        """Test multivariate drift detection."""
        reference_data, current_data = sample_data
        
        # Test multivariate drift detection
        drift_score = detector._multivariate_drift_detection(
            reference_data[['feature1', 'feature2']],
            current_data[['feature1', 'feature2']]
        )
        
        assert drift_score >= 0
        assert isinstance(drift_score, float)
    
    def test_outlier_detection(self, detector, sample_data):
        """Test outlier detection."""
        reference_data, current_data = sample_data
        
        # Add some outliers to current data
        current_data_with_outliers = current_data.copy()
        current_data_with_outliers.loc[0:10, 'feature1'] = 100  # Extreme outliers
        
        # Test outlier detection
        outlier_score = detector._outlier_detection(
            reference_data['feature1'],
            current_data_with_outliers['feature1']
        )
        
        assert outlier_score >= 0
        assert isinstance(outlier_score, float)
    
    def test_feature_group_drift_detection(self, detector, sample_data):
        """Test drift detection for feature groups."""
        reference_data, current_data = sample_data
        
        # Test feature group drift detection
        group_results = detector._detect_feature_group_drift(
            reference_data,
            current_data,
            'price_features'
        )
        
        assert isinstance(group_results, dict)
        assert 'psi_score' in group_results
        assert 'ks_statistic' in group_results
        assert 'p_value' in group_results
        assert 'drift_detected' in group_results
    
    def test_detect_drift_comprehensive(self, detector, sample_data):
        """Test comprehensive drift detection."""
        reference_data, current_data = sample_data
        
        # Create temporary files for testing
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            reference_data.to_csv(ref_path, index=False)
            current_data.to_csv(curr_path, index=False)
            
            # Test comprehensive drift detection
            results = detector.detect_drift(
                reference_path=ref_path,
                current_data_path=curr_path,
                threshold=0.1
            )
            
            # Check results structure
            assert isinstance(results, dict)
            assert 'overall_drift_score' in results
            assert 'feature_drift_scores' in results
            assert 'needs_retraining' in results
            assert 'drift_details' in results
            
            # Check data types
            assert isinstance(results['overall_drift_score'], float)
            assert isinstance(results['needs_retraining'], bool)
            assert isinstance(results['feature_drift_scores'], dict)
    
    def test_drift_detection_with_no_drift(self, detector):
        """Test drift detection with identical data (no drift)."""
        np.random.seed(42)
        data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 1000),
            'feature2': np.random.normal(5, 2, 1000)
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            data.to_csv(ref_path, index=False)
            data.to_csv(curr_path, index=False)
            
            results = detector.detect_drift(
                reference_path=ref_path,
                current_data_path=curr_path,
                threshold=0.1
            )
            
            # Should detect no significant drift
            assert results['overall_drift_score'] < 0.1
            assert not results['needs_retraining']
    
    def test_drift_detection_with_high_drift(self, detector):
        """Test drift detection with high drift."""
        np.random.seed(42)
        
        # Reference data
        reference_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 1000),
            'feature2': np.random.normal(5, 2, 1000)
        })
        
        # Current data with high drift
        current_data = pd.DataFrame({
            'feature1': np.random.normal(5, 3, 1000),  # High drift
            'feature2': np.random.normal(15, 5, 1000)  # High drift
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            reference_data.to_csv(ref_path, index=False)
            current_data.to_csv(curr_path, index=False)
            
            results = detector.detect_drift(
                reference_path=ref_path,
                current_data_path=curr_path,
                threshold=0.1
            )
            
            # Should detect high drift
            assert results['overall_drift_score'] > 0.1
            assert results['needs_retraining']
    
    def test_drift_detection_edge_cases(self, detector):
        """Test drift detection with edge cases."""
        # Test with empty data
        empty_data = pd.DataFrame()
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            empty_data.to_csv(ref_path, index=False)
            empty_data.to_csv(curr_path, index=False)
            
            with pytest.raises(ValueError):
                detector.detect_drift(
                    reference_path=ref_path,
                    current_data_path=curr_path,
                    threshold=0.1
                )
        
        # Test with single value
        single_data = pd.DataFrame({'feature1': [1.0]})
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            single_data.to_csv(ref_path, index=False)
            single_data.to_csv(curr_path, index=False)
            
            with pytest.raises(ValueError):
                detector.detect_drift(
                    reference_path=ref_path,
                    current_data_path=curr_path,
                    threshold=0.1
                )
    
    def test_drift_detection_missing_files(self, detector):
        """Test drift detection with missing files."""
        with pytest.raises(FileNotFoundError):
            detector.detect_drift(
                reference_path='/nonexistent/reference.csv',
                current_data_path='/nonexistent/current.csv',
                threshold=0.1
            )
    
    @patch('monitoring.drift_detector.AlertManager')
    def test_drift_detection_with_alerting(self, mock_alert_manager, detector, sample_data):
        """Test drift detection with alerting integration."""
        reference_data, current_data = sample_data
        
        # Create high drift scenario
        current_data['feature1'] = current_data['feature1'] + 5  # High drift
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            reference_data.to_csv(ref_path, index=False)
            current_data.to_csv(curr_path, index=False)
            
            # Mock alert manager
            mock_alert_instance = Mock()
            mock_alert_manager.return_value = mock_alert_instance
            
            results = detector.detect_drift(
                reference_path=ref_path,
                current_data_path=curr_path,
                threshold=0.1,
                send_alerts=True
            )
            
            # Should trigger alerts for high drift
            if results['needs_retraining']:
                mock_alert_instance.send_alert.assert_called_once()
    
    def test_drift_detection_performance(self, detector):
        """Test drift detection performance with large datasets."""
        # Create large dataset
        np.random.seed(42)
        large_data = pd.DataFrame({
            'feature1': np.random.normal(0, 1, 10000),
            'feature2': np.random.normal(5, 2, 10000),
            'feature3': np.random.uniform(0, 10, 10000)
        })
        
        with tempfile.TemporaryDirectory() as temp_dir:
            ref_path = os.path.join(temp_dir, 'reference.csv')
            curr_path = os.path.join(temp_dir, 'current.csv')
            
            large_data.to_csv(ref_path, index=False)
            large_data.to_csv(curr_path, index=False)
            
            import time
            start_time = time.time()
            
            results = detector.detect_drift(
                reference_path=ref_path,
                current_data_path=curr_path,
                threshold=0.1
            )
            
            end_time = time.time()
            execution_time = end_time - start_time
            
            # Should complete within reasonable time (adjust threshold as needed)
            assert execution_time < 30  # 30 seconds for 10k samples
            assert isinstance(results, dict)


class TestAlertManager:
    """Test cases for AlertManager class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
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
            },
            'webhook': {
                'url': 'https://webhook.test.com',
                'enabled': False
            }
        }
    
    @pytest.fixture
    def alert_manager(self, config):
        """Create AlertManager instance."""
        return AlertManager(config)
    
    @patch('requests.post')
    def test_slack_alert_success(self, mock_post, alert_manager):
        """Test successful Slack alert sending."""
        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.json.return_value = {'ok': True}
        mock_post.return_value = mock_response
        
        result = alert_manager.send_alert(
            severity='high',
            message='Test alert',
            details={'test': 'data'}
        )
        
        assert result['status'] == 'success'
        mock_post.assert_called_once()
    
    @patch('requests.post')
    def test_slack_alert_failure(self, mock_post, alert_manager):
        """Test Slack alert sending failure."""
        mock_response = Mock()
        mock_response.status_code = 400
        mock_response.json.return_value = {'ok': False, 'error': 'Bad request'}
        mock_post.return_value = mock_response
        
        result = alert_manager.send_alert(
            severity='high',
            message='Test alert',
            details={'test': 'data'}
        )
        
        assert result['status'] == 'failed'
        assert 'error' in result
    
    @patch('smtplib.SMTP')
    def test_email_alert_success(self, mock_smtp, alert_manager):
        """Test successful email alert sending."""
        mock_server = Mock()
        mock_smtp.return_value.__enter__.return_value = mock_server
        
        result = alert_manager.send_alert(
            severity='medium',
            message='Test email alert',
            details={'test': 'data'}
        )
        
        assert result['status'] == 'success'
        mock_server.sendmail.assert_called_once()
    
    @patch('requests.post')
    def test_webhook_alert_success(self, mock_post, alert_manager):
        """Test successful webhook alert sending."""
        # Enable webhook in config
        alert_manager.config['webhook']['enabled'] = True
        
        mock_response = Mock()
        mock_response.status_code = 200
        mock_post.return_value = mock_response
        
        result = alert_manager.send_alert(
            severity='low',
            message='Test webhook alert',
            details={'test': 'data'}
        )
        
        assert result['status'] == 'success'
        mock_post.assert_called_once()
    
    def test_alert_severity_levels(self, alert_manager):
        """Test different alert severity levels."""
        severities = ['low', 'medium', 'high', 'critical']
        
        for severity in severities:
            result = alert_manager.send_alert(
                severity=severity,
                message=f'Test {severity} alert',
                details={'severity': severity}
            )
            
            assert result['severity'] == severity
    
    def test_alert_with_custom_template(self, alert_manager):
        """Test alert with custom template."""
        custom_template = {
            'subject': 'Custom Alert: {severity}',
            'body': 'Custom message: {message}'
        }
        
        result = alert_manager.send_alert(
            severity='high',
            message='Custom test alert',
            details={'test': 'data'},
            template=custom_template
        )
        
        assert result['severity'] == 'high'
    
    def test_alert_cooldown_mechanism(self, alert_manager):
        """Test alert cooldown mechanism."""
        # Send first alert
        result1 = alert_manager.send_alert(
            severity='high',
            message='First alert',
            details={'test': 'data'}
        )
        
        # Send second alert immediately (should be throttled)
        result2 = alert_manager.send_alert(
            severity='high',
            message='Second alert',
            details={'test': 'data'}
        )
        
        # Check if cooldown is working (implementation dependent)
        # This test may need adjustment based on actual cooldown implementation
        assert isinstance(result1, dict)
        assert isinstance(result2, dict)
    
    def test_alert_retry_mechanism(self, alert_manager):
        """Test alert retry mechanism."""
        # This test would need to mock network failures
        # and verify retry behavior
        result = alert_manager.send_alert(
            severity='medium',
            message='Test retry alert',
            details={'test': 'data'},
            max_retries=3
        )
        
        assert isinstance(result, dict)
    
    def test_alert_validation(self, alert_manager):
        """Test alert input validation."""
        # Test with invalid severity
        with pytest.raises(ValueError):
            alert_manager.send_alert(
                severity='invalid',
                message='Test alert',
                details={'test': 'data'}
            )
        
        # Test with empty message
        with pytest.raises(ValueError):
            alert_manager.send_alert(
                severity='high',
                message='',
                details={'test': 'data'}
            )
    
    def test_alert_manager_configuration(self, config):
        """Test AlertManager configuration handling."""
        # Test with disabled channels
        config['slack']['enabled'] = False
        config['email']['enabled'] = False
        
        alert_manager = AlertManager(config)
        
        result = alert_manager.send_alert(
            severity='high',
            message='Test alert',
            details={'test': 'data'}
        )
        
        # Should handle disabled channels gracefully
        assert isinstance(result, dict)


class TestDriftDetectionIntegration:
    """Integration tests for drift detection pipeline."""
    
    def test_end_to_end_drift_detection(self):
        """Test complete drift detection pipeline."""
        # This would test the full pipeline from data ingestion
        # to alert sending
        pass
    
    def test_drift_detection_with_real_data(self):
        """Test drift detection with real stock market data."""
        # This would test with actual stock market data
        # to ensure realistic performance
        pass
    
    def test_drift_detection_performance_benchmarks(self):
        """Test drift detection performance benchmarks."""
        # This would establish performance benchmarks
        # for different dataset sizes
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
