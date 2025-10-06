#!/usr/bin/env python3
"""
Unified Model Factory for Stock Price Forecasting
Creates LSTM, CNN+LSTM, and Transformer models with consistent interfaces
"""

from model_lstm import create_model as create_lstm_model
from model_cnn_lstm import create_cnn_lstm_model
from model_transformer import create_transformer_model

def create_model(input_size, model_type='lstm', **kwargs):
    """
    Unified factory function to create different types of models.
    
    Args:
        input_size (int): Number of input features
        model_type (str): Type of model to create
            - 'lstm': Standard LSTM model
            - 'attention_lstm': LSTM with attention mechanism
            - 'cnn_lstm': CNN+LSTM hybrid model
            - 'transformer': Full transformer model
            - 'lightweight_transformer': Lightweight transformer model
        **kwargs: Additional arguments for model initialization
        
    Returns:
        nn.Module: Initialized model
        
    Raises:
        ValueError: If model_type is not supported
    """
    
    model_type = model_type.lower()
    
    if model_type in ['lstm', 'attention_lstm']:
        return create_lstm_model(input_size=input_size, model_type=model_type, **kwargs)
    
    elif model_type == 'cnn_lstm':
        return create_cnn_lstm_model(input_size=input_size, **kwargs)
    
    elif model_type in ['transformer', 'lightweight_transformer']:
        # Map to transformer model types
        transformer_type = 'transformer' if model_type == 'transformer' else 'lightweight'
        return create_transformer_model(input_size=input_size, model_type=transformer_type, **kwargs)
    
    else:
        supported_types = [
            'lstm', 'attention_lstm', 'cnn_lstm', 
            'transformer', 'lightweight_transformer'
        ]
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Supported types: {', '.join(supported_types)}"
        )

def get_model_config(model_type, input_size):
    """
    Get default configuration for a specific model type.
    
    Args:
        model_type (str): Type of model
        input_size (int): Number of input features
        
    Returns:
        dict: Default configuration for the model
    """
    
    model_type = model_type.lower()
    
    if model_type in ['lstm', 'attention_lstm']:
        return {
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2,
            'output_size': 1,
            'bidirectional': False
        }
    
    elif model_type == 'cnn_lstm':
        return {
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2,
            'output_size': 1,
            'num_filters': 32,
            'kernel_sizes': [3, 5, 7],
            'bidirectional': False
        }
    
    elif model_type == 'transformer':
        return {
            'd_model': 128,
            'nhead': 8,
            'num_layers': 4,
            'dim_feedforward': 512,
            'dropout': 0.1,
            'output_size': 1,
            'max_seq_length': 100
        }
    
    elif model_type == 'lightweight_transformer':
        return {
            'd_model': 64,
            'nhead': 4,
            'num_layers': 2,
            'dim_feedforward': 256,
            'dropout': 0.1,
            'output_size': 1
        }
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def get_all_model_types():
    """
    Get list of all supported model types.
    
    Returns:
        list: List of supported model type names
    """
    return [
        'lstm',
        'attention_lstm', 
        'cnn_lstm',
        'transformer',
        'lightweight_transformer'
    ]

def print_model_comparison(input_size=130):
    """
    Print a comparison of all available models.
    
    Args:
        input_size (int): Number of input features for comparison
    """
    print("🏗️ MODEL COMPARISON")
    print("=" * 60)
    
    model_types = get_all_model_types()
    
    for model_type in model_types:
        try:
            config = get_model_config(model_type, input_size)
            model = create_model(input_size, model_type, **config)
            
            print(f"\n📊 {model_type.upper().replace('_', ' ')}")
            print("-" * 40)
            print(f"   Parameters: {model.count_parameters():,}")
            print(f"   Architecture: {type(model).__name__}")
            
            # Model-specific details
            if hasattr(model, 'get_model_summary'):
                summary = model.get_model_summary()
                if 'hidden_size' in summary:
                    print(f"   Hidden Size: {summary['hidden_size']}")
                if 'num_layers' in summary:
                    print(f"   Layers: {summary['num_layers']}")
                if 'd_model' in summary:
                    print(f"   Model Dim: {summary['d_model']}")
                if 'nhead' in summary:
                    print(f"   Attention Heads: {summary['nhead']}")
            
        except Exception as e:
            print(f"\n❌ {model_type.upper()}: Error - {e}")

def main():
    """Test the model factory with all model types."""
    print("🏭 Testing Unified Model Factory")
    print("=" * 50)
    
    input_size = 130  # Number of features in your dataset
    
    # Test model creation for each type
    model_types = get_all_model_types()
    
    for model_type in model_types:
        print(f"\n🧪 Testing {model_type.upper()}...")
        print("-" * 30)
        
        try:
            # Get default config
            config = get_model_config(model_type, input_size)
            print(f"📋 Config: {config}")
            
            # Create model
            model = create_model(input_size, model_type, **config)
            print(f"✅ Model created: {type(model).__name__}")
            print(f"📊 Parameters: {model.count_parameters():,}")
            
            # Test forward pass
            import torch
            sample_input = torch.randn(32, 30, input_size)  # (batch, seq, features)
            
            model.eval()
            with torch.no_grad():
                if model_type in ['lstm', 'attention_lstm', 'cnn_lstm']:
                    output, hidden = model(sample_input)
                else:  # Transformer models
                    output = model(sample_input)
                
                print(f"📤 Output shape: {output.shape}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print("\n" + "=" * 50)
    print("📊 MODEL COMPARISON SUMMARY")
    print("=" * 50)
    print_model_comparison(input_size)

if __name__ == "__main__":
    main()
