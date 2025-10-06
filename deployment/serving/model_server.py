"""
Model Server for Stock Market Forecasting

This module provides model loading, serving, and management capabilities
for the stock market forecasting API. It supports lazy loading, thread safety,
and multiple model architectures.
"""

import asyncio
import logging
import threading
import time
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
import json
import pickle
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import joblib
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Model metadata container."""
    name: str
    version: str
    type: str
    path: str
    input_shape: Tuple[int, ...]
    output_shape: Tuple[int, ...]
    metrics: Dict[str, float]
    created_at: str
    updated_at: str
    preprocessing_config: Dict[str, Any]
    device: str = "cpu"


@dataclass
class PredictionResult:
    """Prediction result container."""
    prediction: float
    confidence: float
    model_name: str
    model_version: str
    latency_ms: float
    metadata: Dict[str, Any]


class ModelLoader:
    """Handles loading and management of individual models."""
    
    def __init__(self, model_path: str, metadata: ModelMetadata):
        """Initialize model loader."""
        self.model_path = model_path
        self.metadata = metadata
        self.model = None
        self.preprocessor = None
        self.postprocessor = None
        self.device = torch.device(metadata.device)
        self._lock = threading.Lock()
        self._loaded = False
        
    async def load_model(self) -> bool:
        """Load the model asynchronously."""
        if self._loaded:
            return True
            
        with self._lock:
            if self._loaded:
                return True
                
            try:
                logger.info(f"Loading model {self.metadata.name} v{self.metadata.version}")
                start_time = time.time()
                
                # Load model based on type
                if self.metadata.type in ['lstm', 'cnn_lstm', 'transformer', 'lightweight_transformer']:
                    await self._load_pytorch_model()
                elif self.metadata.type in ['sklearn', 'xgboost', 'lightgbm']:
                    await self._load_sklearn_model()
                else:
                    raise ValueError(f"Unsupported model type: {self.metadata.type}")
                
                # Load preprocessor
                await self._load_preprocessor()
                
                # Load postprocessor
                await self._load_postprocessor()
                
                load_time = time.time() - start_time
                logger.info(f"Model {self.metadata.name} loaded in {load_time:.2f}s")
                
                self._loaded = True
                return True
                
            except Exception as e:
                logger.error(f"Failed to load model {self.metadata.name}: {e}")
                return False
    
    async def _load_pytorch_model(self):
        """Load PyTorch model."""
        # Load model checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Initialize model architecture
        if self.metadata.type == 'lstm':
            from models.lstm_model import LSTMModel
            self.model = LSTMModel(**checkpoint.get('model_config', {}))
        elif self.metadata.type == 'cnn_lstm':
            from models.cnn_lstm_model import CNNLSTMModel
            self.model = CNNLSTMModel(**checkpoint.get('model_config', {}))
        elif self.metadata.type == 'transformer':
            from models.transformer_model import TransformerModel
            self.model = TransformerModel(**checkpoint.get('model_config', {}))
        elif self.metadata.type == 'lightweight_transformer':
            from models.lightweight_transformer_model import LightweightTransformerModel
            self.model = LightweightTransformerModel(**checkpoint.get('model_config', {}))
        else:
            raise ValueError(f"Unknown PyTorch model type: {self.metadata.type}")
        
        # Load model weights
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"PyTorch model {self.metadata.name} loaded successfully")
    
    async def _load_sklearn_model(self):
        """Load scikit-learn model."""
        self.model = joblib.load(self.model_path)
        logger.info(f"Scikit-learn model {self.metadata.name} loaded successfully")
    
    async def _load_preprocessor(self):
        """Load preprocessing pipeline."""
        preprocessor_path = Path(self.model_path).parent / "preprocessor.pkl"
        
        if preprocessor_path.exists():
            self.preprocessor = joblib.load(preprocessor_path)
            logger.info(f"Preprocessor loaded for {self.metadata.name}")
        else:
            # Create default preprocessor based on metadata
            self.preprocessor = self._create_default_preprocessor()
            logger.info(f"Default preprocessor created for {self.metadata.name}")
    
    async def _load_postprocessor(self):
        """Load postprocessing pipeline."""
        postprocessor_path = Path(self.model_path).parent / "postprocessor.pkl"
        
        if postprocessor_path.exists():
            self.postprocessor = joblib.load(postprocessor_path)
            logger.info(f"Postprocessor loaded for {self.metadata.name}")
        else:
            # Create default postprocessor
            self.postprocessor = self._create_default_postprocessor()
            logger.info(f"Default postprocessor created for {self.metadata.name}")
    
    def _create_default_preprocessor(self):
        """Create default preprocessor based on metadata."""
        config = self.metadata.preprocessing_config
        
        if config.get('scaler_type') == 'standard':
            return StandardScaler()
        elif config.get('scaler_type') == 'minmax':
            return MinMaxScaler()
        else:
            return StandardScaler()  # Default
    
    def _create_default_postprocessor(self):
        """Create default postprocessor."""
        # Simple postprocessor that just returns the prediction
        return lambda x: x
    
    async def predict(self, input_data: np.ndarray, symbol: str = None) -> PredictionResult:
        """Make prediction using the loaded model."""
        if not self._loaded:
            await self.load_model()
        
        if not self._loaded:
            raise RuntimeError(f"Model {self.metadata.name} not loaded")
        
        start_time = time.time()
        
        try:
            # Preprocess input
            if self.preprocessor:
                processed_input = self.preprocessor.transform(input_data)
            else:
                processed_input = input_data
            
            # Make prediction
            if self.metadata.type in ['lstm', 'cnn_lstm', 'transformer', 'lightweight_transformer']:
                prediction = await self._predict_pytorch(processed_input)
            else:
                prediction = await self._predict_sklearn(processed_input)
            
            # Postprocess prediction
            if self.postprocessor:
                final_prediction = self.postprocessor(prediction)
            else:
                final_prediction = prediction
            
            # Calculate confidence (simplified)
            confidence = self._calculate_confidence(processed_input, final_prediction)
            
            latency = (time.time() - start_time) * 1000  # Convert to milliseconds
            
            return PredictionResult(
                prediction=float(final_prediction),
                confidence=float(confidence),
                model_name=self.metadata.name,
                model_version=self.metadata.version,
                latency_ms=latency,
                metadata={
                    'input_shape': input_data.shape,
                    'processed_shape': processed_input.shape,
                    'device': str(self.device)
                }
            )
            
        except Exception as e:
            logger.error(f"Prediction failed for {self.metadata.name}: {e}")
            raise
    
    async def _predict_pytorch(self, input_data: np.ndarray) -> float:
        """Make prediction using PyTorch model."""
        with torch.no_grad():
            # Convert to tensor
            input_tensor = torch.FloatTensor(input_data).unsqueeze(0).to(self.device)
            
            # Make prediction
            output = self.model(input_tensor)
            
            # Extract prediction
            if isinstance(output, torch.Tensor):
                prediction = output.cpu().numpy().flatten()[0]
            else:
                prediction = output
            
            return float(prediction)
    
    async def _predict_sklearn(self, input_data: np.ndarray) -> float:
        """Make prediction using scikit-learn model."""
        # Ensure input is 2D
        if input_data.ndim == 1:
            input_data = input_data.reshape(1, -1)
        
        prediction = self.model.predict(input_data)
        
        if isinstance(prediction, np.ndarray):
            return float(prediction[0])
        else:
            return float(prediction)
    
    def _calculate_confidence(self, input_data: np.ndarray, prediction: float) -> float:
        """Calculate prediction confidence (simplified implementation)."""
        # This is a simplified confidence calculation
        # In practice, you might use uncertainty quantification methods
        
        # Check for NaN or infinite values
        if np.isnan(prediction) or np.isinf(prediction):
            return 0.0
        
        # Check input data quality
        if np.any(np.isnan(input_data)) or np.any(np.isinf(input_data)):
            return 0.3
        
        # Check prediction range (assuming stock prices are positive)
        if prediction <= 0:
            return 0.2
        
        # Basic confidence based on input variance
        input_variance = np.var(input_data)
        if input_variance > 1.0:  # High variance in input
            return 0.6
        elif input_variance > 0.1:
            return 0.8
        else:
            return 0.9
    
    def unload_model(self):
        """Unload the model to free memory."""
        with self._lock:
            if self._loaded:
                self.model = None
                self.preprocessor = None
                self.postprocessor = None
                self._loaded = False
                logger.info(f"Model {self.metadata.name} unloaded")


class ModelServer:
    """Main model server for managing multiple models."""
    
    def __init__(self, config: Dict[str, Any], model_registry=None):
        """Initialize model server."""
        self.config = config
        self.model_registry = model_registry
        self.models: Dict[str, ModelLoader] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=config.get('max_workers', 4))
        self._initialized = False
        
        # Model loading configuration
        self.auto_load = config.get('auto_load', True)
        self.max_models = config.get('max_models', 10)
        self.model_cache_size = config.get('model_cache_size', 5)
        
    async def initialize(self):
        """Initialize the model server."""
        if self._initialized:
            return
        
        logger.info("Initializing model server...")
        
        try:
            # Load models from registry or config
            if self.model_registry:
                await self._load_models_from_registry()
            else:
                await self._load_models_from_config()
            
            self._initialized = True
            logger.info(f"Model server initialized with {len(self.models)} models")
            
        except Exception as e:
            logger.error(f"Failed to initialize model server: {e}")
            raise
    
    async def _load_models_from_registry(self):
        """Load models from model registry."""
        if not self.model_registry:
            return
        
        try:
            # Get available models from registry
            available_models = await self.model_registry.list_models()
            
            for model_info in available_models:
                if len(self.models) >= self.max_models:
                    logger.warning(f"Maximum number of models ({self.max_models}) reached")
                    break
                
                await self._load_single_model(model_info)
                
        except Exception as e:
            logger.error(f"Failed to load models from registry: {e}")
            raise
    
    async def _load_models_from_config(self):
        """Load models from configuration."""
        models_config = self.config.get('models', {})
        
        for model_name, model_config in models_config.items():
            if len(self.models) >= self.max_models:
                logger.warning(f"Maximum number of models ({self.max_models}) reached")
                break
            
            await self._load_single_model_from_config(model_name, model_config)
    
    async def _load_single_model(self, model_info: Dict[str, Any]):
        """Load a single model from registry info."""
        try:
            metadata = ModelMetadata(
                name=model_info['name'],
                version=model_info['version'],
                type=model_info.get('type', 'unknown'),
                path=model_info['path'],
                input_shape=tuple(model_info.get('input_shape', [])),
                output_shape=tuple(model_info.get('output_shape', [])),
                metrics=model_info.get('metrics', {}),
                created_at=model_info.get('created_at', ''),
                updated_at=model_info.get('updated_at', ''),
                preprocessing_config=model_info.get('preprocessing_config', {}),
                device=self.config.get('device', 'cpu')
            )
            
            model_loader = ModelLoader(model_info['path'], metadata)
            
            # Load model if auto_load is enabled
            if self.auto_load:
                await model_loader.load_model()
            
            with self._lock:
                self.models[model_info['name']] = model_loader
            
            logger.info(f"Model {model_info['name']} v{model_info['version']} registered")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_info.get('name', 'unknown')}: {e}")
    
    async def _load_single_model_from_config(self, model_name: str, model_config: Dict[str, Any]):
        """Load a single model from configuration."""
        try:
            metadata = ModelMetadata(
                name=model_name,
                version=model_config.get('version', '1.0.0'),
                type=model_config.get('type', 'unknown'),
                path=model_config['path'],
                input_shape=tuple(model_config.get('input_shape', [])),
                output_shape=tuple(model_config.get('output_shape', [])),
                metrics=model_config.get('metrics', {}),
                created_at=model_config.get('created_at', ''),
                updated_at=model_config.get('updated_at', ''),
                preprocessing_config=model_config.get('preprocessing_config', {}),
                device=self.config.get('device', 'cpu')
            )
            
            model_loader = ModelLoader(model_config['path'], metadata)
            
            # Load model if auto_load is enabled
            if self.auto_load:
                await model_loader.load_model()
            
            with self._lock:
                self.models[model_name] = model_loader
            
            logger.info(f"Model {model_name} v{model_config.get('version', '1.0.0')} registered")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
    
    async def predict(
        self,
        model_name: str,
        input_data: np.ndarray,
        symbol: str = None,
        version: str = None
    ) -> Dict[str, Any]:
        """Make prediction using specified model."""
        with self._lock:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found")
            
            model_loader = self.models[model_name]
        
        # Check version if specified
        if version and model_loader.metadata.version != version:
            raise ValueError(f"Model version mismatch: expected {version}, got {model_loader.metadata.version}")
        
        # Make prediction
        result = await model_loader.predict(input_data, symbol)
        
        return {
            'prediction': result.prediction,
            'confidence': result.confidence,
            'version': result.model_version,
            'latency_ms': result.latency_ms,
            'metadata': result.metadata
        }
    
    async def get_available_models(self) -> List[str]:
        """Get list of available model names."""
        with self._lock:
            return list(self.models.keys())
    
    async def get_active_models(self) -> List[str]:
        """Get list of active (loaded) model names."""
        active_models = []
        
        with self._lock:
            for name, loader in self.models.items():
                if loader._loaded:
                    active_models.append(name)
        
        return active_models
    
    async def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific model."""
        with self._lock:
            if model_name not in self.models:
                return None
            
            loader = self.models[model_name]
            metadata = loader.metadata
            
            return {
                'name': metadata.name,
                'version': metadata.version,
                'type': metadata.type,
                'path': metadata.path,
                'input_shape': metadata.input_shape,
                'output_shape': metadata.output_shape,
                'metrics': metadata.metrics,
                'created_at': metadata.created_at,
                'updated_at': metadata.updated_at,
                'device': metadata.device,
                'loaded': loader._loaded
            }
    
    async def load_model(self, model_name: str) -> bool:
        """Load a specific model."""
        with self._lock:
            if model_name not in self.models:
                return False
            
            model_loader = self.models[model_name]
        
        return await model_loader.load_model()
    
    async def unload_model(self, model_name: str) -> bool:
        """Unload a specific model."""
        with self._lock:
            if model_name not in self.models:
                return False
            
            model_loader = self.models[model_name]
        
        model_loader.unload_model()
        return True
    
    async def reload_model(self, model_name: str) -> bool:
        """Reload a specific model."""
        # Unload first
        await self.unload_model(model_name)
        
        # Load again
        return await self.load_model(model_name)
    
    async def add_model(self, model_info: Dict[str, Any]) -> bool:
        """Add a new model to the server."""
        try:
            await self._load_single_model(model_info)
            return True
        except Exception as e:
            logger.error(f"Failed to add model: {e}")
            return False
    
    async def remove_model(self, model_name: str) -> bool:
        """Remove a model from the server."""
        with self._lock:
            if model_name not in self.models:
                return False
            
            model_loader = self.models[model_name]
            model_loader.unload_model()
            del self.models[model_name]
        
        logger.info(f"Model {model_name} removed from server")
        return True
    
    async def cleanup(self):
        """Cleanup resources."""
        logger.info("Cleaning up model server...")
        
        with self._lock:
            for model_loader in self.models.values():
                model_loader.unload_model()
            self.models.clear()
        
        self._executor.shutdown(wait=True)
        self._initialized = False
        
        logger.info("Model server cleanup completed")


# Utility functions
def create_model_metadata(
    name: str,
    version: str,
    model_type: str,
    model_path: str,
    input_shape: Tuple[int, ...],
    output_shape: Tuple[int, ...] = (1,),
    metrics: Dict[str, float] = None,
    preprocessing_config: Dict[str, Any] = None
) -> ModelMetadata:
    """Create model metadata from parameters."""
    return ModelMetadata(
        name=name,
        version=version,
        type=model_type,
        path=model_path,
        input_shape=input_shape,
        output_shape=output_shape,
        metrics=metrics or {},
        created_at=datetime.now().isoformat(),
        updated_at=datetime.now().isoformat(),
        preprocessing_config=preprocessing_config or {}
    )


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test_model_server():
        """Test the model server functionality."""
        config = {
            'auto_load': True,
            'max_models': 5,
            'device': 'cpu'
        }
        
        server = ModelServer(config)
        await server.initialize()
        
        # Test prediction
        test_input = np.random.randn(1, 10)  # Example input
        
        try:
            available_models = await server.get_available_models()
            print(f"Available models: {available_models}")
            
            if available_models:
                model_name = available_models[0]
                result = await server.predict(model_name, test_input)
                print(f"Prediction result: {result}")
            
        except Exception as e:
            print(f"Test failed: {e}")
        
        await server.cleanup()
    
    asyncio.run(test_model_server())
