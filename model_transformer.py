#!/usr/bin/env python3
"""
Transformer-based Time Series Model for Stock Price Forecasting
Lightweight PyTorch implementation with multi-head attention and positional encoding
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class PositionalEncoding(nn.Module):
    """
    Positional encoding for transformer models.
    Adds position information to input embeddings.
    """
    
    def __init__(self, d_model, max_len=5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model (int): Dimension of the model
            max_len (int): Maximum sequence length
        """
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x):
        """
        Add positional encoding to input.
        
        Args:
            x (torch.Tensor): Input tensor of shape (seq_len, batch_size, d_model)
            
        Returns:
            torch.Tensor: Input with positional encoding added
        """
        return x + self.pe[:x.size(0), :]

class TransformerTimeSeriesModel(nn.Module):
    """
    Transformer-based model for time series forecasting.
    
    Architecture:
    - Input projection layer
    - Positional encoding
    - Multi-head self-attention layers
    - Feed-forward networks
    - Output projection for prediction
    """
    
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=4, 
                 dim_feedforward=512, dropout=0.1, output_size=1, 
                 max_seq_length=100):
        """
        Initialize the transformer time series model.
        
        Args:
            input_size (int): Number of input features
            d_model (int): Dimension of the model
            nhead (int): Number of attention heads
            num_layers (int): Number of transformer layers
            dim_feedforward (int): Dimension of feed-forward networks
            dropout (float): Dropout rate
            output_size (int): Number of output values
            max_seq_length (int): Maximum sequence length for positional encoding
        """
        super(TransformerTimeSeriesModel, self).__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.output_size = output_size
        self.max_seq_length = max_seq_length
        
        # Input projection layer
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_seq_length)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # Output projection
        self.output_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 4, output_size)
        )
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x):
        """
        Forward pass through the transformer model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            torch.Tensor: Predicted values of shape (batch_size, output_size)
        """
        batch_size, seq_len, input_features = x.size()
        
        # Input projection: (batch_size, seq_len, input_size) -> (batch_size, seq_len, d_model)
        x = self.input_projection(x)
        
        # Add positional encoding
        # Transpose for positional encoding: (batch_size, seq_len, d_model) -> (seq_len, batch_size, d_model)
        x = x.transpose(0, 1)
        x = self.pos_encoder(x)
        # Transpose back: (seq_len, batch_size, d_model) -> (batch_size, seq_len, d_model)
        x = x.transpose(0, 1)
        
        # Create attention mask for causal attention (optional for time series)
        # For now, we'll use standard self-attention without masking
        
        # Transformer encoder
        # Input: (batch_size, seq_len, d_model)
        transformer_output = self.transformer_encoder(x)
        # Output: (batch_size, seq_len, d_model)
        
        # Global average pooling over sequence dimension
        # (batch_size, seq_len, d_model) -> (batch_size, d_model)
        pooled_output = torch.mean(transformer_output, dim=1)
        
        # Output projection
        output = self.output_projection(pooled_output)
        
        return output
    
    def count_parameters(self):
        """Count the number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_summary(self):
        """Get a summary of the model architecture and parameters."""
        summary = {
            'model_type': 'Transformer',
            'input_size': self.input_size,
            'd_model': self.d_model,
            'nhead': self.nhead,
            'num_layers': self.num_layers,
            'dim_feedforward': self.dim_feedforward,
            'dropout': self.dropout,
            'output_size': self.output_size,
            'max_seq_length': self.max_seq_length,
            'total_parameters': self.count_parameters(),
            'transformer_parameters': sum(p.numel() for name, p in self.named_parameters() if 'transformer' in name and p.requires_grad),
            'projection_parameters': sum(p.numel() for name, p in self.named_parameters() if 'projection' in name and p.requires_grad)
        }
        return summary

class LightweightTransformerModel(nn.Module):
    """
    A more lightweight transformer model for faster training.
    Uses fewer layers and smaller dimensions.
    """
    
    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2, 
                 dim_feedforward=256, dropout=0.1, output_size=1):
        """
        Initialize the lightweight transformer model.
        
        Args:
            input_size (int): Number of input features
            d_model (int): Dimension of the model (smaller for speed)
            nhead (int): Number of attention heads (smaller for speed)
            num_layers (int): Number of transformer layers (smaller for speed)
            dim_feedforward (int): Dimension of feed-forward networks
            dropout (float): Dropout rate
            output_size (int): Number of output values
        """
        super(LightweightTransformerModel, self).__init__()
        
        self.input_size = input_size
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.output_size = output_size
        
        # Input projection layer
        self.input_projection = nn.Linear(input_size, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model, max_len=100)
        
        # Transformer encoder (fewer layers)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # Simpler output projection
        self.output_projection = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, output_size)
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if param.dim() > 1:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x):
        """
        Forward pass through the lightweight transformer model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_size)
            
        Returns:
            torch.Tensor: Predicted values of shape (batch_size, output_size)
        """
        batch_size, seq_len, input_features = x.size()
        
        # Input projection
        x = self.input_projection(x)
        
        # Add positional encoding
        x = x.transpose(0, 1)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)
        
        # Transformer encoder
        transformer_output = self.transformer_encoder(x)
        
        # Global average pooling
        pooled_output = torch.mean(transformer_output, dim=1)
        
        # Output projection
        output = self.output_projection(pooled_output)
        
        return output
    
    def count_parameters(self):
        """Count the number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_summary(self):
        """Get a summary of the model architecture and parameters."""
        summary = {
            'model_type': 'Lightweight Transformer',
            'input_size': self.input_size,
            'd_model': self.d_model,
            'nhead': self.nhead,
            'num_layers': self.num_layers,
            'dim_feedforward': self.dim_feedforward,
            'dropout': self.dropout,
            'output_size': self.output_size,
            'total_parameters': self.count_parameters()
        }
        return summary

def create_transformer_model(input_size, model_type='transformer', **kwargs):
    """
    Factory function to create transformer models.
    
    Args:
        input_size (int): Number of input features
        model_type (str): Type of transformer ('transformer' or 'lightweight')
        **kwargs: Additional arguments for model initialization
        
    Returns:
        nn.Module: Initialized transformer model
    """
    if model_type.lower() == 'transformer':
        return TransformerTimeSeriesModel(input_size=input_size, **kwargs)
    elif model_type.lower() == 'lightweight':
        return LightweightTransformerModel(input_size=input_size, **kwargs)
    else:
        raise ValueError(f"Unknown transformer type: {model_type}. Supported types: 'transformer', 'lightweight'")

def main():
    """Test the transformer models with sample data."""
    # Model parameters
    input_size = 130  # Number of features in your dataset
    sequence_length = 30
    batch_size = 32
    
    print("🧪 Testing Transformer Models...")
    
    # Test 1: Full Transformer
    print("\n🏗️ Test 1: Full Transformer Model")
    print("-" * 40)
    
    model = create_transformer_model(
        input_size=input_size,
        model_type='transformer',
        d_model=128,
        nhead=8,
        num_layers=4
    )
    
    # Print model summary
    summary = model.get_model_summary()
    print("📊 Model Summary:")
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    # Create sample input
    sample_input = torch.randn(batch_size, sequence_length, input_size)
    print(f"\n📥 Sample input shape: {sample_input.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output = model(sample_input)
        print(f"📤 Output shape: {output.shape}")
    
    print("✅ Full Transformer model test completed successfully!")
    
    # Test 2: Lightweight Transformer
    print("\n🏗️ Test 2: Lightweight Transformer Model")
    print("-" * 40)
    
    lightweight_model = create_transformer_model(
        input_size=input_size,
        model_type='lightweight',
        d_model=64,
        nhead=4,
        num_layers=2
    )
    
    # Print model summary
    summary = lightweight_model.get_model_summary()
    print("📊 Model Summary:")
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    # Forward pass
    lightweight_model.eval()
    with torch.no_grad():
        output = lightweight_model(sample_input)
        print(f"📤 Output shape: {output.shape}")
    
    print("✅ Lightweight Transformer model test completed successfully!")

if __name__ == "__main__":
    main()
