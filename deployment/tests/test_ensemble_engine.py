"""
Unit tests for ensemble engine functionality.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch
import tempfile
import os

from ensemble_engine import (
    EnsembleEngine, EnsembleConfig, ModelPrediction,
    SimpleAveragingEnsemble, WeightedAveragingEnsemble, StackingEnsemble
)


class TestModelPrediction:
    """Test ModelPrediction dataclass."""
    
    def test_model_prediction_creation(self):
        """Test ModelPrediction creation."""
        prediction = ModelPrediction(
            model_name="lstm",
            model_version="v1.0",
            prediction=100.5,
            confidence=0.8,
            metadata={"test": "data"}
        )
        
        assert prediction.model_name == "lstm"
        assert prediction.model_version == "v1.0"
        assert prediction.prediction == 100.5
        assert prediction.confidence == 0.8
        assert prediction.metadata == {"test": "data"}


class TestSimpleAveragingEnsemble:
    """Test SimpleAveragingEnsemble class."""
    
    def test_combine_predictions(self):
        """Test simple averaging combination."""
        ensemble = SimpleAveragingEnsemble()
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {}),
            ModelPrediction("model3", "v1.0", 90.0, 0.7, {})
        ]
        
        result = ensemble.combine_predictions(predictions)
        
        assert result['prediction'] == 100.0  # (100 + 110 + 90) / 3
        assert result['num_models'] == 3
        assert result['method'] == 'simple_averaging'
        assert 'variance' in result
        assert 'std' in result
    
    def test_get_confidence(self):
        """Test confidence calculation."""
        ensemble = SimpleAveragingEnsemble()
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 100.0, 0.9, {}),
            ModelPrediction("model3", "v1.0", 100.0, 0.7, {})
        ]
        
        confidence = ensemble.get_confidence(predictions)
        
        # Should be high confidence since all predictions are identical
        assert confidence > 0.9
    
    def test_empty_predictions(self):
        """Test handling of empty predictions."""
        ensemble = SimpleAveragingEnsemble()
        
        with pytest.raises(ValueError):
            ensemble.combine_predictions([])


class TestWeightedAveragingEnsemble:
    """Test WeightedAveragingEnsemble class."""
    
    def test_combine_predictions(self):
        """Test weighted averaging combination."""
        weights = {"model1": 0.5, "model2": 0.3, "model3": 0.2}
        ensemble = WeightedAveragingEnsemble(weights)
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {}),
            ModelPrediction("model3", "v1.0", 90.0, 0.7, {})
        ]
        
        result = ensemble.combine_predictions(predictions)
        
        expected = 100.0 * 0.5 + 110.0 * 0.3 + 90.0 * 0.2
        assert abs(result['prediction'] - expected) < 1e-10
        assert result['num_models'] == 3
        assert result['method'] == 'weighted_averaging'
    
    def test_weight_normalization(self):
        """Test weight normalization."""
        weights = {"model1": 2.0, "model2": 3.0, "model3": 5.0}
        ensemble = WeightedAveragingEnsemble(weights)
        
        # Weights should be normalized to sum to 1
        total_weight = sum(ensemble.weights.values())
        assert abs(total_weight - 1.0) < 1e-10
    
    def test_zero_weights_fallback(self):
        """Test fallback to simple averaging when all weights are zero."""
        weights = {"model1": 0.0, "model2": 0.0, "model3": 0.0}
        ensemble = WeightedAveragingEnsemble(weights)
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {}),
            ModelPrediction("model3", "v1.0", 90.0, 0.7, {})
        ]
        
        result = ensemble.combine_predictions(predictions)
        
        # Should fallback to simple averaging
        assert result['prediction'] == 100.0


class TestStackingEnsemble:
    """Test StackingEnsemble class."""
    
    @patch('joblib.load')
    def test_combine_predictions(self, mock_load):
        """Test stacking combination."""
        # Mock meta-learner
        mock_meta_learner = Mock()
        mock_meta_learner.predict.return_value = np.array([105.0])
        mock_load.return_value = mock_meta_learner
        
        ensemble = StackingEnsemble("dummy_path.pkl")
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {}),
            ModelPrediction("model3", "v1.0", 90.0, 0.7, {})
        ]
        
        result = ensemble.combine_predictions(predictions)
        
        assert result['prediction'] == 105.0
        assert result['num_models'] == 3
        assert result['method'] == 'stacking'
        assert 'base_predictions' in result
    
    @patch('joblib.load')
    def test_get_confidence_with_proba(self, mock_load):
        """Test confidence calculation with predict_proba."""
        # Mock meta-learner with predict_proba
        mock_meta_learner = Mock()
        mock_meta_learner.predict.return_value = np.array([105.0])
        mock_meta_learner.predict_proba.return_value = np.array([[0.1, 0.9]])
        mock_load.return_value = mock_meta_learner
        
        ensemble = StackingEnsemble("dummy_path.pkl")
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {})
        ]
        
        confidence = ensemble.get_confidence(predictions)
        
        # Should use meta-learner confidence
        assert confidence > 0.8


class TestEnsembleEngine:
    """Test EnsembleEngine class."""
    
    def test_simple_avg_engine(self):
        """Test ensemble engine with simple averaging."""
        config = EnsembleConfig(method="simple_avg")
        engine = EnsembleEngine(config)
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {})
        ]
        
        for pred in predictions:
            engine.add_prediction(pred)
        
        result = engine.get_ensemble_prediction()
        
        assert result['prediction'] == 105.0
        assert result['method'] == 'simple_averaging'
        assert 'confidence' in result
        assert 'timestamp' in result
    
    def test_weighted_avg_engine(self):
        """Test ensemble engine with weighted averaging."""
        config = EnsembleConfig(
            method="weighted_avg",
            weights={"model1": 0.7, "model2": 0.3}
        )
        engine = EnsembleEngine(config)
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {})
        ]
        
        for pred in predictions:
            engine.add_prediction(pred)
        
        result = engine.get_ensemble_prediction()
        
        expected = 100.0 * 0.7 + 110.0 * 0.3
        assert abs(result['prediction'] - expected) < 1e-10
        assert result['method'] == 'weighted_averaging'
    
    @patch('joblib.load')
    def test_stacking_engine(self, mock_load):
        """Test ensemble engine with stacking."""
        # Mock meta-learner
        mock_meta_learner = Mock()
        mock_meta_learner.predict.return_value = np.array([105.0])
        mock_load.return_value = mock_meta_learner
        
        config = EnsembleConfig(
            method="stacking",
            meta_learner_path="dummy_path.pkl"
        )
        engine = EnsembleEngine(config)
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {})
        ]
        
        for pred in predictions:
            engine.add_prediction(pred)
        
        result = engine.get_ensemble_prediction()
        
        assert result['prediction'] == 105.0
        assert result['method'] == 'stacking'
    
    def test_clear_predictions(self):
        """Test clearing predictions."""
        config = EnsembleConfig(method="simple_avg")
        engine = EnsembleEngine(config)
        
        prediction = ModelPrediction("model1", "v1.0", 100.0, 0.8, {})
        engine.add_prediction(prediction)
        
        assert len(engine.model_predictions) == 1
        
        engine.clear_predictions()
        
        assert len(engine.model_predictions) == 0
    
    def test_get_model_status(self):
        """Test getting model status."""
        config = EnsembleConfig(method="simple_avg")
        engine = EnsembleEngine(config)
        
        prediction = ModelPrediction("model1", "v1.0", 100.0, 0.8, {})
        engine.add_prediction(prediction)
        
        status = engine.get_model_status()
        
        assert status['ensemble_method'] == 'simple_avg'
        assert status['num_models'] == 1
        assert 'model1' in status['models']
    
    def test_fallback_method(self):
        """Test fallback method when ensemble fails."""
        config = EnsembleConfig(
            method="weighted_avg",
            weights={},  # Empty weights should cause fallback
            fallback_method="simple_avg"
        )
        engine = EnsembleEngine(config)
        
        predictions = [
            ModelPrediction("model1", "v1.0", 100.0, 0.8, {}),
            ModelPrediction("model2", "v1.0", 110.0, 0.9, {})
        ]
        
        for pred in predictions:
            engine.add_prediction(pred)
        
        result = engine.get_ensemble_prediction()
        
        # Should fallback to simple averaging
        assert result['method'] == 'fallback_simple_avg'
        assert result['prediction'] == 105.0
    
    def test_invalid_method(self):
        """Test invalid ensemble method."""
        config = EnsembleConfig(method="invalid_method")
        
        with pytest.raises(ValueError):
            EnsembleEngine(config)


class TestEnsembleConfig:
    """Test EnsembleConfig dataclass."""
    
    def test_ensemble_config_creation(self):
        """Test EnsembleConfig creation."""
        config = EnsembleConfig(
            method="weighted_avg",
            weights={"model1": 0.5, "model2": 0.5},
            meta_learner_path="path/to/meta_learner.pkl"
        )
        
        assert config.method == "weighted_avg"
        assert config.weights == {"model1": 0.5, "model2": 0.5}
        assert config.meta_learner_path == "path/to/meta_learner.pkl"
        assert config.fallback_method == "simple_avg"  # Default value


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

