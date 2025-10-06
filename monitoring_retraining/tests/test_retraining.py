"""
Unit tests for retraining functionality.

Tests cover:
- Data sampling and splitting
- Retraining orchestration
- Model validation
- Model registry integration
- End-to-end retraining pipeline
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

from retrain.data_sampler import DataSampler
from retrain.retrain_manager import RetrainManager
from retrain.validation_suite import ValidationSuite
from registry.model_registry_integration import ModelRegistryIntegration


class TestDataSampler:
    """Test cases for DataSampler class."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample time series data for testing."""
        np.random.seed(42)
        
        # Create time series data
        dates = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        n_samples = len(dates)
        
        data = pd.DataFrame({
            'timestamp': dates,
            'open': np.random.uniform(90, 110, n_samples),
            'high': np.random.uniform(95, 115, n_samples),
            'low': np.random.uniform(85, 105, n_samples),
            'close': np.random.uniform(90, 110, n_samples),
            'volume': np.random.uniform(1000000, 5000000, n_samples),
            'rsi': np.random.uniform(20, 80, n_samples),
            'macd': np.random.uniform(-2, 2, n_samples),
            'target': np.random.uniform(90, 110, n_samples)
        })
        
        return data
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'data_sampling': {
                'train_ratio': 0.7,
                'validation_ratio': 0.15,
                'test_ratio': 0.15,
                'min_samples': 100,
                'max_samples': 10000
            },
            'data_path': '/tmp/test_data',
            'model_path': '/tmp/test_models'
        }
    
    @pytest.fixture
    def sampler(self, config):
        """Create DataSampler instance."""
        return DataSampler(config)
    
    def test_data_sampling_basic(self, sampler, sample_data):
        """Test basic data sampling functionality."""
        train_data, val_data, test_data = sampler.sample_data(
            data=sample_data,
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
        
        # Check data types
        assert isinstance(train_data, pd.DataFrame)
        assert isinstance(val_data, pd.DataFrame)
        assert isinstance(test_data, pd.DataFrame)
        
        # Check data is not empty
        assert len(train_data) > 0
        assert len(val_data) > 0
        assert len(test_data) > 0
        
        # Check chronological order
        assert train_data['timestamp'].max() <= val_data['timestamp'].min()
        assert val_data['timestamp'].max() <= test_data['timestamp'].min()
    
    def test_data_sampling_ratios(self, sampler, sample_data):
        """Test data sampling respects specified ratios."""
        train_data, val_data, test_data = sampler.sample_data(
            data=sample_data,
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
        
        total_samples = len(train_data) + len(val_data) + len(test_data)
        
        # Check ratios are approximately correct (within 5% tolerance)
        train_ratio = len(train_data) / total_samples
        val_ratio = len(val_data) / total_samples
        test_ratio = len(test_data) / total_samples
        
        assert abs(train_ratio - 0.7) < 0.05
        assert abs(val_ratio - 0.15) < 0.05
        assert abs(test_ratio - 0.15) < 0.05
    
    def test_data_sampling_min_samples(self, sampler, sample_data):
        """Test data sampling respects minimum sample requirements."""
        # Test with very small dataset
        small_data = sample_data.head(50)
        
        with pytest.raises(ValueError):
            sampler.sample_data(
                data=small_data,
                start_date='2023-01-01',
                end_date='2023-01-31'
            )
    
    def test_data_sampling_max_samples(self, sampler, sample_data):
        """Test data sampling respects maximum sample limits."""
        # Test with large dataset
        large_data = pd.concat([sample_data] * 10)  # 10x larger
        
        train_data, val_data, test_data = sampler.sample_data(
            data=large_data,
            start_date='2023-01-01',
            end_date='2023-12-31'
        )
        
        total_samples = len(train_data) + len(val_data) + len(test_data)
        assert total_samples <= 10000  # max_samples
    
    def test_data_sampling_date_filtering(self, sampler, sample_data):
        """Test data sampling with date filtering."""
        train_data, val_data, test_data = sampler.sample_data(
            data=sample_data,
            start_date='2023-06-01',
            end_date='2023-08-31'
        )
        
        # Check all data is within date range
        all_data = pd.concat([train_data, val_data, test_data])
        assert all_data['timestamp'].min() >= pd.Timestamp('2023-06-01')
        assert all_data['timestamp'].max() <= pd.Timestamp('2023-08-31')
    
    def test_data_sampling_feature_selection(self, sampler, sample_data):
        """Test data sampling with feature selection."""
        features = ['timestamp', 'open', 'close', 'volume', 'target']
        
        train_data, val_data, test_data = sampler.sample_data(
            data=sample_data,
            start_date='2023-01-01',
            end_date='2023-12-31',
            features=features
        )
        
        # Check only selected features are present
        for data in [train_data, val_data, test_data]:
            assert set(data.columns) == set(features)
    
    def test_data_sampling_outlier_handling(self, sampler, sample_data):
        """Test data sampling with outlier handling."""
        # Add outliers to data
        data_with_outliers = sample_data.copy()
        data_with_outliers.loc[0:10, 'close'] = 1000  # Extreme outliers
        
        train_data, val_data, test_data = sampler.sample_data(
            data=data_with_outliers,
            start_date='2023-01-01',
            end_date='2023-12-31',
            handle_outliers=True
        )
        
        # Check outliers are handled (implementation dependent)
        assert isinstance(train_data, pd.DataFrame)
        assert isinstance(val_data, pd.DataFrame)
        assert isinstance(test_data, pd.DataFrame)
    
    def test_data_sampling_sequence_creation(self, sampler, sample_data):
        """Test sequence creation for time series models."""
        sequences = sampler.create_sequences(
            data=sample_data,
            sequence_length=30,
            target_column='target'
        )
        
        # Check sequence structure
        assert isinstance(sequences, dict)
        assert 'X' in sequences
        assert 'y' in sequences
        
        # Check sequence dimensions
        X, y = sequences['X'], sequences['y']
        assert X.shape[1] == 30  # sequence length
        assert len(X) == len(y)
    
    def test_data_sampling_validation(self, sampler):
        """Test data sampling input validation."""
        # Test with empty data
        empty_data = pd.DataFrame()
        
        with pytest.raises(ValueError):
            sampler.sample_data(
                data=empty_data,
                start_date='2023-01-01',
                end_date='2023-12-31'
            )
        
        # Test with invalid date range
        sample_data = pd.DataFrame({
            'timestamp': pd.date_range('2023-01-01', periods=100),
            'value': np.random.randn(100)
        })
        
        with pytest.raises(ValueError):
            sampler.sample_data(
                data=sample_data,
                start_date='2023-12-31',
                end_date='2023-01-01'  # End before start
            )


class TestRetrainManager:
    """Test cases for RetrainManager class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'retraining': {
                'schedule': '0 2 * * 1',
                'data_sampling': {
                    'train_ratio': 0.7,
                    'validation_ratio': 0.15,
                    'test_ratio': 0.15
                },
                'training': {
                    'batch_size': 32,
                    'epochs': 10,
                    'learning_rate': 0.001,
                    'architectures': ['lstm', 'transformer']
                },
                'validation': {
                    'timeout_minutes': 30,
                    'required_metrics': ['rmse', 'mape']
                }
            },
            'data_path': '/tmp/test_data',
            'model_path': '/tmp/test_models',
            'registry_path': '/tmp/test_registry'
        }
    
    @pytest.fixture
    def retrain_manager(self, config):
        """Create RetrainManager instance."""
        return RetrainManager(config)
    
    @patch('retrain.retrain_manager.DataSampler')
    @patch('retrain.retrain_manager.ValidationSuite')
    @patch('retrain.retrain_manager.ModelRegistryIntegration')
    def test_should_retrain_true(self, mock_registry, mock_validator, mock_sampler, retrain_manager):
        """Test should_retrain returns True when conditions are met."""
        # Mock drift detection results
        retrain_manager._check_drift_conditions = Mock(return_value=True)
        retrain_manager._check_performance_degradation = Mock(return_value=True)
        retrain_manager._check_schedule = Mock(return_value=True)
        
        result = retrain_manager.should_retrain()
        
        assert result is True
    
    @patch('retrain.retrain_manager.DataSampler')
    @patch('retrain.retrain_manager.ValidationSuite')
    @patch('retrain.retrain_manager.ModelRegistryIntegration')
    def test_should_retrain_false(self, mock_registry, mock_validator, mock_sampler, retrain_manager):
        """Test should_retrain returns False when conditions are not met."""
        # Mock no retraining conditions
        retrain_manager._check_drift_conditions = Mock(return_value=False)
        retrain_manager._check_performance_degradation = Mock(return_value=False)
        retrain_manager._check_schedule = Mock(return_value=False)
        
        result = retrain_manager.should_retrain()
        
        assert result is False
    
    @patch('retrain.retrain_manager.DataSampler')
    @patch('retrain.retrain_manager.ValidationSuite')
    @patch('retrain.retrain_manager.ModelRegistryIntegration')
    def test_execute_retraining_success(self, mock_registry, mock_validator, mock_sampler, retrain_manager):
        """Test successful retraining execution."""
        # Mock successful retraining
        mock_sampler_instance = Mock()
        mock_sampler.return_value = mock_sampler_instance
        mock_sampler_instance.sample_data.return_value = (
            pd.DataFrame({'feature1': [1, 2, 3]}),
            pd.DataFrame({'feature1': [4, 5, 6]}),
            pd.DataFrame({'feature1': [7, 8, 9]})
        )
        
        retrain_manager._train_models = Mock(return_value={'status': 'success'})
        retrain_manager._validate_candidates = Mock(return_value={'status': 'success'})
        retrain_manager._promote_best_model = Mock(return_value={'status': 'success'})
        
        result = retrain_manager.execute_retraining()
        
        assert result['status'] == 'success'
        assert 'training_results' in result
        assert 'validation_results' in result
        assert 'promotion_results' in result
    
    @patch('retrain.retrain_manager.DataSampler')
    @patch('retrain.retrain_manager.ValidationSuite')
    @patch('retrain.retrain_manager.ModelRegistryIntegration')
    def test_execute_retraining_failure(self, mock_registry, mock_validator, mock_sampler, retrain_manager):
        """Test retraining execution failure."""
        # Mock retraining failure
        retrain_manager._train_models = Mock(side_effect=Exception("Training failed"))
        
        result = retrain_manager.execute_retraining()
        
        assert result['status'] == 'failed'
        assert 'error' in result
    
    def test_train_models_single_architecture(self, retrain_manager):
        """Test training single model architecture."""
        # Mock training data
        train_data = pd.DataFrame({
            'feature1': np.random.randn(100),
            'target': np.random.randn(100)
        })
        val_data = pd.DataFrame({
            'feature1': np.random.randn(20),
            'target': np.random.randn(20)
        })
        
        # Mock model training
        with patch('torch.nn.Module') as mock_model:
            mock_model.return_value = Mock()
            
            result = retrain_manager._train_models(
                train_data=train_data,
                val_data=val_data,
                architectures=['lstm']
            )
            
            assert isinstance(result, dict)
            assert 'models' in result
    
    def test_train_models_multiple_architectures(self, retrain_manager):
        """Test training multiple model architectures."""
        # Mock training data
        train_data = pd.DataFrame({
            'feature1': np.random.randn(100),
            'target': np.random.randn(100)
        })
        val_data = pd.DataFrame({
            'feature1': np.random.randn(20),
            'target': np.random.randn(20)
        })
        
        # Mock model training
        with patch('torch.nn.Module') as mock_model:
            mock_model.return_value = Mock()
            
            result = retrain_manager._train_models(
                train_data=train_data,
                val_data=val_data,
                architectures=['lstm', 'transformer']
            )
            
            assert isinstance(result, dict)
            assert 'models' in result
            assert len(result['models']) == 2
    
    def test_validate_candidates(self, retrain_manager):
        """Test candidate model validation."""
        # Mock candidate models
        candidates = [
            {'model_path': '/tmp/model1', 'architecture': 'lstm'},
            {'model_path': '/tmp/model2', 'architecture': 'transformer'}
        ]
        
        # Mock validation
        with patch('retrain.retrain_manager.ValidationSuite') as mock_validator:
            mock_validator_instance = Mock()
            mock_validator.return_value = mock_validator_instance
            mock_validator_instance.validate_candidate.return_value = {
                'status': 'passed',
                'metrics': {'rmse': 0.1, 'mape': 0.05}
            }
            
            result = retrain_manager._validate_candidates(
                candidates=candidates,
                test_data=pd.DataFrame({'feature1': [1, 2, 3]})
            )
            
            assert isinstance(result, dict)
            assert 'validated_models' in result
    
    def test_promote_best_model(self, retrain_manager):
        """Test best model promotion."""
        # Mock validated models
        validated_models = [
            {
                'model_path': '/tmp/model1',
                'metrics': {'rmse': 0.1, 'mape': 0.05},
                'score': 0.95
            },
            {
                'model_path': '/tmp/model2',
                'metrics': {'rmse': 0.12, 'mape': 0.06},
                'score': 0.90
            }
        ]
        
        # Mock model registry
        with patch('retrain.retrain_manager.ModelRegistryIntegration') as mock_registry:
            mock_registry_instance = Mock()
            mock_registry.return_value = mock_registry_instance
            mock_registry_instance.promote_candidate.return_value = {
                'status': 'success',
                'model_version': 'v1.2.3'
            }
            
            result = retrain_manager._promote_best_model(validated_models)
            
            assert result['status'] == 'success'
            assert 'model_version' in result


class TestValidationSuite:
    """Test cases for ValidationSuite class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'validation': {
                'timeout_minutes': 30,
                'required_metrics': ['rmse', 'mape', 'directional_accuracy'],
                'statistical_tests': ['t_test', 'wilcoxon'],
                'economic_tests': ['sharpe_ratio', 'max_drawdown']
            }
        }
    
    @pytest.fixture
    def validator(self, config):
        """Create ValidationSuite instance."""
        return ValidationSuite(config)
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions for testing."""
        np.random.seed(42)
        
        # Create sample predictions and actual values
        actual = np.random.uniform(90, 110, 100)
        predicted = actual + np.random.normal(0, 2, 100)  # Add some noise
        
        return actual, predicted
    
    def test_validate_candidate_success(self, validator, sample_predictions):
        """Test successful candidate validation."""
        actual, predicted = sample_predictions
        
        # Mock model loading and prediction
        with patch('torch.load') as mock_load:
            mock_model = Mock()
            mock_model.eval.return_value = mock_model
            mock_model.return_value = predicted
            mock_load.return_value = mock_model
            
            # Mock test data
            test_data = pd.DataFrame({
                'feature1': np.random.randn(100),
                'target': actual
            })
            
            result = validator.validate_candidate(
                model_path='/tmp/test_model',
                test_data_path='/tmp/test_data.csv'
            )
            
            assert result['status'] == 'passed'
            assert 'metrics' in result
            assert 'statistical_tests' in result
            assert 'economic_tests' in result
    
    def test_validate_candidate_failure(self, validator):
        """Test candidate validation failure."""
        # Mock model loading failure
        with patch('torch.load', side_effect=Exception("Model loading failed")):
            result = validator.validate_candidate(
                model_path='/tmp/nonexistent_model',
                test_data_path='/tmp/test_data.csv'
            )
            
            assert result['status'] == 'failed'
            assert 'error' in result
    
    def test_calculate_numeric_metrics(self, validator, sample_predictions):
        """Test numeric metrics calculation."""
        actual, predicted = sample_predictions
        
        metrics = validator._calculate_numeric_metrics(actual, predicted)
        
        # Check required metrics are present
        required_metrics = ['rmse', 'mape', 'mae', 'r2', 'directional_accuracy']
        for metric in required_metrics:
            assert metric in metrics
            assert isinstance(metrics[metric], (int, float))
    
    def test_statistical_tests(self, validator, sample_predictions):
        """Test statistical tests."""
        actual, predicted = sample_predictions
        
        # Test t-test
        t_test_result = validator._t_test(actual, predicted)
        assert isinstance(t_test_result, dict)
        assert 'statistic' in t_test_result
        assert 'p_value' in t_test_result
        
        # Test Wilcoxon test
        wilcoxon_result = validator._wilcoxon_test(actual, predicted)
        assert isinstance(wilcoxon_result, dict)
        assert 'statistic' in wilcoxon_result
        assert 'p_value' in wilcoxon_result
    
    def test_economic_tests(self, validator, sample_predictions):
        """Test economic tests."""
        actual, predicted = sample_predictions
        
        # Test Sharpe ratio
        sharpe_ratio = validator._calculate_sharpe_ratio(actual, predicted)
        assert isinstance(sharpe_ratio, float)
        
        # Test max drawdown
        max_drawdown = validator._calculate_max_drawdown(actual, predicted)
        assert isinstance(max_drawdown, float)
        assert max_drawdown >= 0
    
    def test_robustness_tests(self, validator, sample_predictions):
        """Test robustness tests."""
        actual, predicted = sample_predictions
        
        # Test cross-validation
        cv_results = validator._cross_validation_test(
            actual, predicted, n_folds=5
        )
        assert isinstance(cv_results, dict)
        assert 'mean_score' in cv_results
        assert 'std_score' in cv_results
        
        # Test bootstrap
        bootstrap_results = validator._bootstrap_test(
            actual, predicted, n_bootstrap=100
        )
        assert isinstance(bootstrap_results, dict)
        assert 'mean_score' in bootstrap_results
        assert 'confidence_interval' in bootstrap_results
    
    def test_validation_timeout(self, validator):
        """Test validation timeout handling."""
        # Mock slow validation
        with patch('time.sleep', side_effect=lambda x: None):
            with patch.object(validator, '_calculate_numeric_metrics', 
                            side_effect=lambda *args: time.sleep(100)):
                
                result = validator.validate_candidate(
                    model_path='/tmp/test_model',
                    test_data_path='/tmp/test_data.csv',
                    timeout_seconds=1
                )
                
                assert result['status'] == 'timeout'
    
    def test_validation_gating_rules(self, validator, sample_predictions):
        """Test validation gating rules."""
        actual, predicted = sample_predictions
        
        # Test with good performance
        good_metrics = {
            'rmse': 0.05,
            'mape': 0.03,
            'directional_accuracy': 0.85
        }
        
        gating_result = validator._apply_gating_rules(good_metrics)
        assert gating_result['passed'] is True
        
        # Test with poor performance
        poor_metrics = {
            'rmse': 0.5,
            'mape': 0.3,
            'directional_accuracy': 0.45
        }
        
        gating_result = validator._apply_gating_rules(poor_metrics)
        assert gating_result['passed'] is False


class TestModelRegistryIntegration:
    """Test cases for ModelRegistryIntegration class."""
    
    @pytest.fixture
    def config(self):
        """Create test configuration."""
        return {
            'model_registry': {
                'backend': 'local',
                'versioning': {
                    'scheme': 'semantic',
                    'keep_versions': 10
                },
                'promotion': {
                    'min_validation_score': 0.8,
                    'max_validation_drop': 0.05
                }
            },
            'registry_path': '/tmp/test_registry'
        }
    
    @pytest.fixture
    def registry(self, config):
        """Create ModelRegistryIntegration instance."""
        return ModelRegistryIntegration(config)
    
    def test_register_candidate(self, registry):
        """Test candidate model registration."""
        # Mock model metadata
        metadata = {
            'model_type': 'lstm',
            'training_date': '2023-12-01',
            'validation_metrics': {'rmse': 0.1, 'mape': 0.05},
            'feature_importance': {'feature1': 0.3, 'feature2': 0.7}
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('shutil.copy2') as mock_copy:
                result = registry.register_candidate(
                    model_path='/tmp/test_model',
                    metadata=metadata
                )
                
                assert result['status'] == 'success'
                assert 'candidate_id' in result
                assert 'version' in result
    
    def test_promote_candidate(self, registry):
        """Test candidate model promotion."""
        # Mock validation metrics
        validation_metrics = {
            'rmse': 0.08,
            'mape': 0.04,
            'directional_accuracy': 0.85
        }
        
        with patch('os.path.exists', return_value=True):
            with patch('shutil.copy2') as mock_copy:
                result = registry.promote_candidate(
                    candidate_id='candidate_123',
                    validation_metrics=validation_metrics
                )
                
                assert result['status'] == 'success'
                assert 'model_version' in result
                assert 'promotion_time' in result
    
    def test_rollback_model(self, registry):
        """Test model rollback."""
        with patch('os.path.exists', return_value=True):
            with patch('shutil.copy2') as mock_copy:
                result = registry.rollback_model(
                    target_version='v1.1.0'
                )
                
                assert result['status'] == 'success'
                assert 'rollback_time' in result
    
    def test_list_models(self, registry):
        """Test model listing."""
        with patch('os.listdir') as mock_listdir:
            mock_listdir.return_value = ['v1.0.0', 'v1.1.0', 'v1.2.0']
            
            models = registry.list_models()
            
            assert isinstance(models, list)
            assert len(models) == 3
    
    def test_get_model_metadata(self, registry):
        """Test model metadata retrieval."""
        with patch('os.path.exists', return_value=True):
            with patch('builtins.open', mock_open(read_data='{"rmse": 0.1}')):
                metadata = registry.get_model_metadata('v1.2.0')
                
                assert isinstance(metadata, dict)
                assert 'rmse' in metadata
    
    def test_compare_models(self, registry):
        """Test model comparison."""
        with patch.object(registry, 'get_model_metadata') as mock_metadata:
            mock_metadata.side_effect = [
                {'rmse': 0.1, 'mape': 0.05},
                {'rmse': 0.12, 'mape': 0.06}
            ]
            
            comparison = registry.compare_models('v1.1.0', 'v1.2.0')
            
            assert isinstance(comparison, dict)
            assert 'v1.1.0' in comparison
            assert 'v1.2.0' in comparison
            assert 'improvement' in comparison


class TestRetrainingIntegration:
    """Integration tests for retraining pipeline."""
    
    def test_end_to_end_retraining(self):
        """Test complete retraining pipeline."""
        # This would test the full pipeline from data sampling
        # to model promotion
        pass
    
    def test_retraining_with_real_data(self):
        """Test retraining with real stock market data."""
        # This would test with actual stock market data
        # to ensure realistic performance
        pass
    
    def test_retraining_performance_benchmarks(self):
        """Test retraining performance benchmarks."""
        # This would establish performance benchmarks
        # for different dataset sizes and model architectures
        pass


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
