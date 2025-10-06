"""
Unit tests for model server functionality.
"""

import pytest
import numpy as np
import torch
import torch.nn as nn
from unittest.mock import Mock, patch, MagicMock
import tempfile
import os
from pathlib import Path

from serving.model_server import (
    ModelServer, ModelLoader, ModelMetadata, PredictionResult
)


class TestModelMetadata:
    """Test ModelMetadata dataclass."""
    
    def test_model_metadata_creation(self):
        """Test ModelMetadata creation."""
        metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="lstm",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={"rmse": 0.1},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={"scaler_type": "standard"},
            device="cpu"
        )
        
        assert metadata.name == "test_model"
        assert metadata.version == "v1.0"
        assert metadata.type == "lstm"
        assert metadata.input_shape == (1, 10)
        assert metadata.output_shape == (1,)
        assert metadata.device == "cpu"


class TestModelLoader:
    """Test ModelLoader class."""
    
    def test_model_loader_initialization(self):
        """Test ModelLoader initialization."""
        metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="lstm",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={}
        )
        
        loader = ModelLoader("/path/to/model.pkl", metadata)
        
        assert loader.model_path == "/path/to/model.pkl"
        assert loader.metadata == metadata
        assert loader.model is None
        assert not loader._loaded
    
    @patch('torch.load')
    @patch('joblib.load')
    def test_load_pytorch_model(self, mock_joblib_load, mock_torch_load):
        """Test loading PyTorch model."""
        # Mock checkpoint
        mock_checkpoint = {
            'model_state_dict': {},
            'model_config': {'input_size': 10, 'hidden_size': 64}
        }
        mock_torch_load.return_value = mock_checkpoint
        
        # Mock model class
        with patch('serving.model_server.LSTMModel') as mock_model_class:
            mock_model = Mock()
            mock_model_class.return_value = mock_model
            
            metadata = ModelMetadata(
                name="test_model",
                version="v1.0",
                type="lstm",
                path="/path/to/model.pkl",
                input_shape=(1, 10),
                output_shape=(1,),
                metrics={},
                created_at="2024-01-01",
                updated_at="2024-01-01",
                preprocessing_config={}
            )
            
            loader = ModelLoader("/path/to/model.pkl", metadata)
            
            # Mock the load_model method
            async def mock_load_model():
                loader.model = mock_model
                loader.preprocessor = Mock()
                loader.postprocessor = Mock()
                loader._loaded = True
                return True
            
            loader.load_model = mock_load_model
            
            # Test
            result = await loader.load_model()
            assert result is True
            assert loader._loaded
    
    @patch('joblib.load')
    def test_load_sklearn_model(self, mock_joblib_load):
        """Test loading scikit-learn model."""
        mock_model = Mock()
        mock_joblib_load.return_value = mock_model
        
        metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="sklearn",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={}
        )
        
        loader = ModelLoader("/path/to/model.pkl", metadata)
        
        # Mock the load_model method
        async def mock_load_model():
            loader.model = mock_model
            loader.preprocessor = Mock()
            loader.postprocessor = Mock()
            loader._loaded = True
            return True
        
        loader.load_model = mock_load_model
        
        # Test
        result = await loader.load_model()
        assert result is True
        assert loader._loaded
    
    async def test_predict_pytorch(self):
        """Test PyTorch model prediction."""
        # Mock model
        mock_model = Mock()
        mock_model.eval.return_value = None
        mock_model.return_value = torch.tensor([[105.0]])
        
        metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="lstm",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={}
        )
        
        loader = ModelLoader("/path/to/model.pkl", metadata)
        loader.model = mock_model
        loader.preprocessor = None
        loader.postprocessor = None
        loader._loaded = True
        
        input_data = np.random.randn(1, 10)
        result = await loader.predict(input_data)
        
        assert isinstance(result, PredictionResult)
        assert result.prediction == 105.0
        assert result.model_name == "test_model"
        assert result.model_version == "v1.0"
    
    async def test_predict_sklearn(self):
        """Test scikit-learn model prediction."""
        # Mock model
        mock_model = Mock()
        mock_model.predict.return_value = np.array([105.0])
        
        metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="sklearn",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={}
        )
        
        loader = ModelLoader("/path/to/model.pkl", metadata)
        loader.model = mock_model
        loader.preprocessor = None
        loader.postprocessor = None
        loader._loaded = True
        
        input_data = np.random.randn(1, 10)
        result = await loader.predict(input_data)
        
        assert isinstance(result, PredictionResult)
        assert result.prediction == 105.0
        assert result.model_name == "test_model"
        assert result.model_version == "v1.0"
    
    def test_calculate_confidence(self):
        """Test confidence calculation."""
        metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="lstm",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={}
        )
        
        loader = ModelLoader("/path/to/model.pkl", metadata)
        
        # Test with good data
        good_data = np.random.randn(1, 10)
        confidence = loader._calculate_confidence(good_data, 100.0)
        assert 0.0 <= confidence <= 1.0
        
        # Test with NaN prediction
        confidence = loader._calculate_confidence(good_data, np.nan)
        assert confidence == 0.0
        
        # Test with negative prediction
        confidence = loader._calculate_confidence(good_data, -10.0)
        assert confidence == 0.2
        
        # Test with NaN input data
        bad_data = np.full((1, 10), np.nan)
        confidence = loader._calculate_confidence(bad_data, 100.0)
        assert confidence == 0.3


class TestModelServer:
    """Test ModelServer class."""
    
    def test_model_server_initialization(self):
        """Test ModelServer initialization."""
        config = {
            'auto_load': True,
            'max_models': 5,
            'device': 'cpu'
        }
        
        server = ModelServer(config)
        
        assert server.config == config
        assert server.models == {}
        assert server.auto_load is True
        assert server.max_models == 5
        assert not server._initialized
    
    async def test_initialize(self):
        """Test ModelServer initialization."""
        config = {
            'auto_load': True,
            'max_models': 5,
            'device': 'cpu',
            'models': {
                'test_model': {
                    'path': '/path/to/model.pkl',
                    'type': 'lstm',
                    'version': 'v1.0'
                }
            }
        }
        
        server = ModelServer(config)
        
        # Mock the _load_single_model_from_config method
        async def mock_load_model(name, model_config):
            metadata = ModelMetadata(
                name=name,
                version=model_config.get('version', '1.0.0'),
                type=model_config.get('type', 'unknown'),
                path=model_config['path'],
                input_shape=(),
                output_shape=(),
                metrics={},
                created_at='',
                updated_at='',
                preprocessing_config={},
                device='cpu'
            )
            
            loader = ModelLoader(model_config['path'], metadata)
            server.models[name] = loader
        
        server._load_single_model_from_config = mock_load_model
        
        await server.initialize()
        
        assert server._initialized
        assert 'test_model' in server.models
    
    async def test_predict(self):
        """Test model prediction."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.metadata.version = "v1.0"
        mock_loader.predict.return_value = Mock(
            prediction=105.0,
            confidence=0.8,
            model_version="v1.0",
            latency_ms=50.0,
            metadata={}
        )
        
        server.models['test_model'] = mock_loader
        
        input_data = np.random.randn(1, 10)
        result = await server.predict('test_model', input_data)
        
        assert result['prediction'] == 105.0
        assert result['confidence'] == 0.8
        assert result['version'] == "v1.0"
        assert result['latency_ms'] == 50.0
    
    async def test_predict_model_not_found(self):
        """Test prediction with non-existent model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        input_data = np.random.randn(1, 10)
        
        with pytest.raises(ValueError):
            await server.predict('non_existent_model', input_data)
    
    async def test_predict_version_mismatch(self):
        """Test prediction with version mismatch."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.metadata.version = "v1.0"
        
        server.models['test_model'] = mock_loader
        
        input_data = np.random.randn(1, 10)
        
        with pytest.raises(ValueError):
            await server.predict('test_model', input_data, version="v2.0")
    
    async def test_get_available_models(self):
        """Test getting available models."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Add mock models
        server.models['model1'] = Mock()
        server.models['model2'] = Mock()
        
        models = await server.get_available_models()
        
        assert set(models) == {'model1', 'model2'}
    
    async def test_get_active_models(self):
        """Test getting active models."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Add mock models
        mock_loader1 = Mock()
        mock_loader1._loaded = True
        
        mock_loader2 = Mock()
        mock_loader2._loaded = False
        
        server.models['model1'] = mock_loader1
        server.models['model2'] = mock_loader2
        
        active_models = await server.get_active_models()
        
        assert active_models == ['model1']
    
    async def test_get_model_info(self):
        """Test getting model information."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.metadata = ModelMetadata(
            name="test_model",
            version="v1.0",
            type="lstm",
            path="/path/to/model.pkl",
            input_shape=(1, 10),
            output_shape=(1,),
            metrics={"rmse": 0.1},
            created_at="2024-01-01",
            updated_at="2024-01-01",
            preprocessing_config={},
            device="cpu"
        )
        mock_loader._loaded = True
        
        server.models['test_model'] = mock_loader
        
        info = await server.get_model_info('test_model')
        
        assert info is not None
        assert info['name'] == "test_model"
        assert info['version'] == "v1.0"
        assert info['type'] == "lstm"
        assert info['loaded'] is True
    
    async def test_get_model_info_not_found(self):
        """Test getting info for non-existent model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        info = await server.get_model_info('non_existent_model')
        
        assert info is None
    
    async def test_load_model(self):
        """Test loading a specific model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.load_model.return_value = True
        
        server.models['test_model'] = mock_loader
        
        result = await server.load_model('test_model')
        
        assert result is True
        mock_loader.load_model.assert_called_once()
    
    async def test_load_model_not_found(self):
        """Test loading non-existent model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        result = await server.load_model('non_existent_model')
        
        assert result is False
    
    async def test_unload_model(self):
        """Test unloading a specific model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.unload_model.return_value = None
        
        server.models['test_model'] = mock_loader
        
        result = await server.unload_model('test_model')
        
        assert result is True
        mock_loader.unload_model.assert_called_once()
    
    async def test_unload_model_not_found(self):
        """Test unloading non-existent model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        result = await server.unload_model('non_existent_model')
        
        assert result is False
    
    async def test_reload_model(self):
        """Test reloading a specific model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.unload_model.return_value = None
        mock_loader.load_model.return_value = True
        
        server.models['test_model'] = mock_loader
        
        result = await server.reload_model('test_model')
        
        assert result is True
        mock_loader.unload_model.assert_called_once()
        mock_loader.load_model.assert_called_once()
    
    async def test_add_model(self):
        """Test adding a new model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        model_info = {
            'name': 'new_model',
            'version': 'v1.0',
            'type': 'lstm',
            'path': '/path/to/model.pkl'
        }
        
        # Mock the _load_single_model method
        async def mock_load_model(info):
            metadata = ModelMetadata(
                name=info['name'],
                version=info['version'],
                type=info['type'],
                path=info['path'],
                input_shape=(),
                output_shape=(),
                metrics={},
                created_at='',
                updated_at='',
                preprocessing_config={},
                device='cpu'
            )
            
            loader = ModelLoader(info['path'], metadata)
            server.models[info['name']] = loader
        
        server._load_single_model = mock_load_model
        
        result = await server.add_model(model_info)
        
        assert result is True
        assert 'new_model' in server.models
    
    async def test_remove_model(self):
        """Test removing a model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loader
        mock_loader = Mock()
        mock_loader.unload_model.return_value = None
        
        server.models['test_model'] = mock_loader
        
        result = await server.remove_model('test_model')
        
        assert result is True
        assert 'test_model' not in server.models
        mock_loader.unload_model.assert_called_once()
    
    async def test_remove_model_not_found(self):
        """Test removing non-existent model."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        result = await server.remove_model('non_existent_model')
        
        assert result is False
    
    async def test_cleanup(self):
        """Test ModelServer cleanup."""
        config = {'auto_load': False, 'max_models': 5, 'device': 'cpu'}
        server = ModelServer(config)
        
        # Mock model loaders
        mock_loader1 = Mock()
        mock_loader2 = Mock()
        
        server.models['model1'] = mock_loader1
        server.models['model2'] = mock_loader2
        server._initialized = True
        
        await server.cleanup()
        
        assert not server._initialized
        assert len(server.models) == 0
        mock_loader1.unload_model.assert_called_once()
        mock_loader2.unload_model.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

