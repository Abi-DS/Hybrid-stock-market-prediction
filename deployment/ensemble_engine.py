"""
Ensemble Engine for Stock Market Forecasting

This module provides ensemble methods for combining predictions from multiple
deep learning models (LSTM, CNN+LSTM, Transformer, Lightweight Transformer).

Supported ensemble methods:
- Simple Averaging
- Weighted Averaging (based on validation performance)
- Stacking (meta-learner approach)
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import json
import yaml
import joblib
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from abc import ABC, abstractmethod

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelPrediction:
    """Container for model prediction results."""
    model_name: str
    model_version: str
    prediction: float
    confidence: float
    metadata: Dict[str, Any]


@dataclass
class EnsembleConfig:
    """Configuration for ensemble methods."""
    method: str  # 'simple_avg', 'weighted_avg', 'stacking'
    weights: Optional[Dict[str, float]] = None
    meta_learner_path: Optional[str] = None
    validation_metrics: Optional[Dict[str, Dict[str, float]]] = None
    fallback_method: str = 'simple_avg'


class BaseEnsembleMethod(ABC):
    """Abstract base class for ensemble methods."""
    
    @abstractmethod
    def combine_predictions(self, predictions: List[ModelPrediction]) -> Dict[str, Any]:
        """Combine multiple model predictions."""
        pass
    
    @abstractmethod
    def get_confidence(self, predictions: List[ModelPrediction]) -> float:
        """Calculate ensemble confidence."""
        pass


class SimpleAveragingEnsemble(BaseEnsembleMethod):
    """Simple averaging ensemble method."""
    
    def combine_predictions(self, predictions: List[ModelPrediction]) -> Dict[str, Any]:
        """Combine predictions using simple averaging."""
        if not predictions:
            raise ValueError("No predictions provided")
        
        # Calculate mean prediction
        mean_prediction = np.mean([p.prediction for p in predictions])
        
        # Calculate prediction variance (uncertainty)
        pred_variance = np.var([p.prediction for p in predictions])
        
        return {
            'prediction': float(mean_prediction),
            'variance': float(pred_variance),
            'std': float(np.sqrt(pred_variance)),
            'num_models': len(predictions),
            'method': 'simple_averaging'
        }
    
    def get_confidence(self, predictions: List[ModelPrediction]) -> float:
        """Calculate confidence based on prediction agreement."""
        if len(predictions) <= 1:
            return 0.5
        
        # Calculate coefficient of variation (lower = higher confidence)
        predictions_array = np.array([p.prediction for p in predictions])
        mean_pred = np.mean(predictions_array)
        std_pred = np.std(predictions_array)
        
        if mean_pred == 0:
            return 0.5
        
        cv = std_pred / abs(mean_pred)
        # Convert CV to confidence (0-1 scale, lower CV = higher confidence)
        confidence = max(0.0, min(1.0, 1.0 - cv))
        
        return confidence


class WeightedAveragingEnsemble(BaseEnsembleMethod):
    """Weighted averaging ensemble method based on validation performance."""
    
    def __init__(self, weights: Dict[str, float]):
        """Initialize with model weights."""
        self.weights = weights
        self._normalize_weights()
    
    def _normalize_weights(self):
        """Normalize weights to sum to 1."""
        total_weight = sum(self.weights.values())
        if total_weight > 0:
            self.weights = {k: v / total_weight for k, v in self.weights.items()}
        else:
            # Equal weights if all weights are zero
            num_models = len(self.weights)
            self.weights = {k: 1.0 / num_models for k in self.weights.keys()}
    
    def combine_predictions(self, predictions: List[ModelPrediction]) -> Dict[str, Any]:
        """Combine predictions using weighted averaging."""
        if not predictions:
            raise ValueError("No predictions provided")
        
        weighted_sum = 0.0
        total_weight = 0.0
        weighted_variance = 0.0
        
        for pred in predictions:
            weight = self.weights.get(pred.model_name, 0.0)
            weighted_sum += pred.prediction * weight
            total_weight += weight
        
        if total_weight == 0:
            # Fallback to simple averaging
            return SimpleAveragingEnsemble().combine_predictions(predictions)
        
        mean_prediction = weighted_sum / total_weight
        
        # Calculate weighted variance
        for pred in predictions:
            weight = self.weights.get(pred.model_name, 0.0)
            weighted_variance += weight * (pred.prediction - mean_prediction) ** 2
        
        return {
            'prediction': float(mean_prediction),
            'variance': float(weighted_variance),
            'std': float(np.sqrt(weighted_variance)),
            'num_models': len(predictions),
            'method': 'weighted_averaging',
            'weights_used': {p.model_name: self.weights.get(p.model_name, 0.0) for p in predictions}
        }
    
    def get_confidence(self, predictions: List[ModelPrediction]) -> float:
        """Calculate confidence based on weighted prediction agreement."""
        if len(predictions) <= 1:
            return 0.5
        
        # Weighted confidence calculation
        total_weight = 0.0
        weighted_confidence = 0.0
        
        for pred in predictions:
            weight = self.weights.get(pred.model_name, 0.0)
            weighted_confidence += pred.confidence * weight
            total_weight += weight
        
        if total_weight == 0:
            return 0.5
        
        return weighted_confidence / total_weight


class StackingEnsemble(BaseEnsembleMethod):
    """Stacking ensemble method using meta-learner."""
    
    def __init__(self, meta_learner_path: str):
        """Initialize with meta-learner model."""
        self.meta_learner_path = meta_learner_path
        self.meta_learner = None
        self._load_meta_learner()
    
    def _load_meta_learner(self):
        """Load the trained meta-learner."""
        try:
            self.meta_learner = joblib.load(self.meta_learner_path)
            logger.info(f"Loaded meta-learner from {self.meta_learner_path}")
        except Exception as e:
            logger.error(f"Failed to load meta-learner: {e}")
            raise
    
    def combine_predictions(self, predictions: List[ModelPrediction]) -> Dict[str, Any]:
        """Combine predictions using stacking meta-learner."""
        if not predictions:
            raise ValueError("No predictions provided")
        
        if self.meta_learner is None:
            raise ValueError("Meta-learner not loaded")
        
        # Prepare features for meta-learner (base model predictions)
        base_predictions = np.array([[p.prediction] for p in predictions]).reshape(1, -1)
        
        # Get meta-learner prediction
        meta_prediction = self.meta_learner.predict(base_predictions)[0]
        
        # Calculate meta-learner confidence (if available)
        if hasattr(self.meta_learner, 'predict_proba'):
            try:
                meta_confidence = np.max(self.meta_learner.predict_proba(base_predictions))
            except:
                meta_confidence = 0.8  # Default confidence
        else:
            meta_confidence = 0.8
        
        return {
            'prediction': float(meta_prediction),
            'variance': float(np.var([p.prediction for p in predictions])),
            'std': float(np.std([p.prediction for p in predictions])),
            'num_models': len(predictions),
            'method': 'stacking',
            'meta_learner_confidence': float(meta_confidence),
            'base_predictions': {p.model_name: p.prediction for p in predictions}
        }
    
    def get_confidence(self, predictions: List[ModelPrediction]) -> float:
        """Calculate confidence based on meta-learner and base model agreement."""
        if len(predictions) <= 1:
            return 0.5
        
        # Combine meta-learner confidence with base model agreement
        base_confidence = np.mean([p.confidence for p in predictions])
        
        # Get meta-learner confidence
        if hasattr(self.meta_learner, 'predict_proba'):
            try:
                base_predictions = np.array([[p.prediction] for p in predictions]).reshape(1, -1)
                meta_confidence = np.max(self.meta_learner.predict_proba(base_predictions))
            except:
                meta_confidence = 0.8
        else:
            meta_confidence = 0.8
        
        # Weighted combination of base and meta confidence
        ensemble_confidence = 0.7 * meta_confidence + 0.3 * base_confidence
        
        return float(ensemble_confidence)


class EnsembleEngine:
    """Main ensemble engine for combining multiple model predictions."""
    
    def __init__(self, config: EnsembleConfig):
        """Initialize ensemble engine with configuration."""
        self.config = config
        self.ensemble_method = self._create_ensemble_method()
        self.model_predictions: Dict[str, ModelPrediction] = {}
        self._lock = threading.Lock()
        
        logger.info(f"Initialized ensemble engine with method: {config.method}")
    
    def _create_ensemble_method(self) -> BaseEnsembleMethod:
        """Create the appropriate ensemble method based on configuration."""
        if self.config.method == 'simple_avg':
            return SimpleAveragingEnsemble()
        elif self.config.method == 'weighted_avg':
            if not self.config.weights:
                raise ValueError("Weights required for weighted averaging")
            return WeightedAveragingEnsemble(self.config.weights)
        elif self.config.method == 'stacking':
            if not self.config.meta_learner_path:
                raise ValueError("Meta-learner path required for stacking")
            return StackingEnsemble(self.config.meta_learner_path)
        else:
            raise ValueError(f"Unknown ensemble method: {self.config.method}")
    
    def add_prediction(self, prediction: ModelPrediction):
        """Add a model prediction to the ensemble."""
        with self._lock:
            self.model_predictions[prediction.model_name] = prediction
    
    def get_ensemble_prediction(self) -> Dict[str, Any]:
        """Get the ensemble prediction combining all model predictions."""
        with self._lock:
            if not self.model_predictions:
                raise ValueError("No model predictions available")
            
            predictions = list(self.model_predictions.values())
            
            try:
                result = self.ensemble_method.combine_predictions(predictions)
                result['confidence'] = self.ensemble_method.get_confidence(predictions)
                result['timestamp'] = pd.Timestamp.now().isoformat()
                result['model_predictions'] = {
                    p.model_name: {
                        'prediction': p.prediction,
                        'confidence': p.confidence,
                        'version': p.model_version
                    } for p in predictions
                }
                
                return result
                
            except Exception as e:
                logger.error(f"Ensemble prediction failed: {e}")
                # Fallback to simple averaging
                if self.config.fallback_method == 'simple_avg':
                    fallback_method = SimpleAveragingEnsemble()
                    result = fallback_method.combine_predictions(predictions)
                    result['confidence'] = fallback_method.get_confidence(predictions)
                    result['method'] = 'fallback_simple_avg'
                    result['error'] = str(e)
                    return result
                else:
                    raise
    
    def clear_predictions(self):
        """Clear all stored predictions."""
        with self._lock:
            self.model_predictions.clear()
    
    def get_model_status(self) -> Dict[str, Any]:
        """Get status of all models in the ensemble."""
        with self._lock:
            return {
                'ensemble_method': self.config.method,
                'num_models': len(self.model_predictions),
                'models': {
                    name: {
                        'version': pred.model_version,
                        'last_prediction': pred.prediction,
                        'confidence': pred.confidence
                    } for name, pred in self.model_predictions.items()
                }
            }


class EnsembleTrainer:
    """Trainer for ensemble methods, particularly stacking meta-learner."""
    
    def __init__(self, base_models: Dict[str, Any], validation_data: Tuple[np.ndarray, np.ndarray]):
        """Initialize ensemble trainer."""
        self.base_models = base_models
        self.X_val, self.y_val = validation_data
        self.meta_learner = None
    
    def train_stacking_meta_learner(self, meta_learner_type: str = 'ridge', **kwargs) -> Ridge:
        """Train a stacking meta-learner on base model predictions."""
        logger.info("Training stacking meta-learner...")
        
        # Generate base model predictions on validation set
        base_predictions = []
        model_names = []
        
        for model_name, model in self.base_models.items():
            try:
                # Get predictions from base model
                if hasattr(model, 'predict'):
                    pred = model.predict(self.X_val)
                elif hasattr(model, 'forward'):
                    # PyTorch model
                    model.eval()
                    with torch.no_grad():
                        X_tensor = torch.FloatTensor(self.X_val)
                        pred = model(X_tensor).cpu().numpy().flatten()
                else:
                    logger.warning(f"Unknown model type for {model_name}")
                    continue
                
                base_predictions.append(pred)
                model_names.append(model_name)
                
            except Exception as e:
                logger.error(f"Failed to get predictions from {model_name}: {e}")
                continue
        
        if not base_predictions:
            raise ValueError("No valid base model predictions")
        
        # Stack base predictions as features
        X_meta = np.column_stack(base_predictions)
        
        # Train meta-learner
        if meta_learner_type == 'ridge':
            self.meta_learner = Ridge(alpha=kwargs.get('alpha', 1.0))
        else:
            raise ValueError(f"Unknown meta-learner type: {meta_learner_type}")
        
        self.meta_learner.fit(X_meta, self.y_val)
        
        # Calculate meta-learner performance
        meta_pred = self.meta_learner.predict(X_meta)
        meta_mse = mean_squared_error(self.y_val, meta_pred)
        
        logger.info(f"Meta-learner trained. MSE: {meta_mse:.6f}")
        logger.info(f"Meta-learner coefficients: {dict(zip(model_names, self.meta_learner.coef_))}")
        
        return self.meta_learner
    
    def save_meta_learner(self, path: str):
        """Save the trained meta-learner."""
        if self.meta_learner is None:
            raise ValueError("No meta-learner trained")
        
        joblib.dump(self.meta_learner, path)
        logger.info(f"Meta-learner saved to {path}")
    
    def calculate_optimal_weights(self) -> Dict[str, float]:
        """Calculate optimal weights for weighted averaging based on validation performance."""
        weights = {}
        
        for model_name, model in self.base_models.items():
            try:
                # Get predictions from base model
                if hasattr(model, 'predict'):
                    pred = model.predict(self.X_val)
                elif hasattr(model, 'forward'):
                    # PyTorch model
                    model.eval()
                    with torch.no_grad():
                        X_tensor = torch.FloatTensor(self.X_val)
                        pred = model(X_tensor).cpu().numpy().flatten()
                else:
                    continue
                
                # Calculate MSE (lower is better)
                mse = mean_squared_error(self.y_val, pred)
                
                # Convert MSE to weight (inverse relationship)
                weights[model_name] = 1.0 / (1.0 + mse)
                
            except Exception as e:
                logger.error(f"Failed to calculate weight for {model_name}: {e}")
                continue
        
        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v / total_weight for k, v in weights.items()}
        
        logger.info(f"Calculated optimal weights: {weights}")
        return weights


def load_ensemble_config(config_path: str) -> EnsembleConfig:
    """Load ensemble configuration from file."""
    config_path = Path(config_path)
    
    if config_path.suffix == '.json':
        with open(config_path, 'r') as f:
            config_data = json.load(f)
    elif config_path.suffix in ['.yaml', '.yml']:
        with open(config_path, 'r') as f:
            config_data = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config file format: {config_path.suffix}")
    
    return EnsembleConfig(**config_data)


def create_ensemble_from_models(
    model_paths: Dict[str, str],
    ensemble_method: str = 'simple_avg',
    weights: Optional[Dict[str, float]] = None,
    meta_learner_path: Optional[str] = None
) -> EnsembleEngine:
    """Create an ensemble engine from model paths."""
    
    config = EnsembleConfig(
        method=ensemble_method,
        weights=weights,
        meta_learner_path=meta_learner_path
    )
    
    return EnsembleEngine(config)


# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    config = EnsembleConfig(
        method='weighted_avg',
        weights={
            'lstm': 0.3,
            'transformer': 0.4,
            'cnn_lstm': 0.2,
            'lightweight_transformer': 0.1
        }
    )
    
    # Create ensemble engine
    ensemble = EnsembleEngine(config)
    
    # Add some example predictions
    predictions = [
        ModelPrediction('lstm', 'v1.0', 100.5, 0.8, {}),
        ModelPrediction('transformer', 'v1.0', 101.2, 0.9, {}),
        ModelPrediction('cnn_lstm', 'v1.0', 99.8, 0.7, {}),
        ModelPrediction('lightweight_transformer', 'v1.0', 100.1, 0.85, {})
    ]
    
    for pred in predictions:
        ensemble.add_prediction(pred)
    
    # Get ensemble prediction
    result = ensemble.get_ensemble_prediction()
    print(f"Ensemble prediction: {result}")
    
    # Get model status
    status = ensemble.get_model_status()
    print(f"Model status: {status}")
