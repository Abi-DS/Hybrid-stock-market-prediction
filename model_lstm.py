#!/usr/bin/env python3
"""
LSTM Model for Stock Price Forecasting
PyTorch implementation with configurable architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class LSTMModel(nn.Module):
    """
    LSTM-based model for stock price forecasting.
    
    Architecture:
    - LSTM layers for sequence processing
    - Dropout for regularization
    - Fully connected layers for final prediction
    """
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, 
                 dropout=0.2, output_size=1, bidirectional=False):
        """
        Initialize the LSTM model.
        
        Args:
            input_size (int): Number of input features
            hidden_size (int): Number of hidden units in LSTM layers
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate for regularization
            output_size (int): Number of output values (default: 1 for next-day close)
            bidirectional (bool): Whether to use bidirectional LSTM
        """
        super(LSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        self.bidirectional = bidirectional
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(lstm_output_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.fc3 = nn.Linear(hidden_size // 4, output_size)
        
        # Batch normalization for better training stability
        self.bn1 = nn.BatchNorm1d(hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 4)
        
        # Initialize weights
        self._init_weights()
        
    def _init_weights(self):
        """Initialize model weights using Xavier initialization."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    # Use orthogonal initialization for LSTM weights
                    nn.init.orthogonal_(param)
                elif param.dim() > 1:  # Only initialize multi-dimensional weights
                    # Use Xavier initialization for linear layers
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x, hidden=None):
        """
        Forward pass through the model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_size)
            hidden (tuple, optional): Initial hidden state and cell state
            
        Returns:
            torch.Tensor: Predicted values of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # Initialize hidden state if not provided
        if hidden is None:
            device = x.device
            num_directions = 2 if self.bidirectional else 1
            h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
            c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
            hidden = (h0, c0)
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Take the last output from the sequence
        # lstm_out shape: (batch_size, sequence_length, hidden_size * num_directions)
        last_output = lstm_out[:, -1, :]  # Shape: (batch_size, hidden_size * num_directions)
        
        # Apply dropout
        last_output = self.dropout_layer(last_output)
        
        # Fully connected layers with batch normalization and activation
        out = F.relu(self.bn1(self.fc1(last_output)))
        out = self.dropout_layer(out)
        
        out = F.relu(self.bn2(self.fc2(out)))
        out = self.dropout_layer(out)
        
        # Final prediction layer
        out = self.fc3(out)
        
        return out, hidden
    
    def get_hidden_size(self):
        """Get the effective hidden size considering bidirectional setting."""
        return self.hidden_size * 2 if self.bidirectional else self.hidden_size
    
    def count_parameters(self):
        """Count the number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_summary(self):
        """Get a summary of the model architecture and parameters."""
        summary = {
            'model_type': 'LSTM',
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'output_size': self.output_size,
            'bidirectional': self.bidirectional,
            'total_parameters': self.count_parameters(),
            'lstm_parameters': sum(p.numel() for name, p in self.named_parameters() if 'lstm' in name and p.requires_grad),
            'fc_parameters': sum(p.numel() for name, p in self.named_parameters() if 'fc' in name and p.requires_grad)
        }
        return summary

class AttentionLSTM(nn.Module):
    """
    LSTM model with attention mechanism for better sequence modeling.
    """
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, 
                 dropout=0.2, output_size=1, bidirectional=False):
        """
        Initialize the Attention LSTM model.
        
        Args:
            input_size (int): Number of input features
            hidden_size (int): Number of hidden units in LSTM layers
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate for regularization
            output_size (int): Number of output values
            bidirectional (bool): Whether to use bidirectional LSTM
        """
        super(AttentionLSTM, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        self.bidirectional = bidirectional
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_output_size,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Dropout layer
        self.dropout_layer = nn.Dropout(dropout)
        
        # Fully connected layers
        self.fc1 = nn.Linear(lstm_output_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.fc3 = nn.Linear(hidden_size // 4, output_size)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_size // 2)
        self.bn2 = nn.BatchNorm1d(hidden_size // 4)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    nn.init.orthogonal_(param)
                elif param.dim() > 1:  # Only initialize multi-dimensional weights
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)
    
    def forward(self, x, hidden=None):
        """
        Forward pass through the attention LSTM model.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, sequence_length, input_size)
            hidden (tuple, optional): Initial hidden state and cell state
            
        Returns:
            torch.Tensor: Predicted values of shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        
        # Initialize hidden state if not provided
        if hidden is None:
            device = x.device
            num_directions = 2 if self.bidirectional else 1
            h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
            c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
            hidden = (h0, c0)
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(x, hidden)
        
        # Apply attention mechanism
        # lstm_out shape: (batch_size, sequence_length, hidden_size * num_directions)
        attended_output, attention_weights = self.attention(
            lstm_out, lstm_out, lstm_out
        )
        
        # Global average pooling over sequence dimension
        # attended_output shape: (batch_size, sequence_length, hidden_size * num_directions)
        pooled_output = torch.mean(attended_output, dim=1)  # Shape: (batch_size, hidden_size * num_directions)
        
        # Apply dropout
        pooled_output = self.dropout_layer(pooled_output)
        
        # Fully connected layers
        out = F.relu(self.bn1(self.fc1(pooled_output)))
        out = self.dropout_layer(out)
        
        out = F.relu(self.bn2(self.fc2(out)))
        out = self.dropout_layer(out)
        
        # Final prediction layer
        out = self.fc3(out)
        
        return out, hidden, attention_weights
    
    def count_parameters(self):
        """Count the number of trainable parameters in the model."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_model(input_size, model_type='lstm', **kwargs):
    """
    Factory function to create different types of models.
    
    Args:
        input_size (int): Number of input features
        model_type (str): Type of model ('lstm' or 'attention_lstm')
        **kwargs: Additional arguments for model initialization
        
    Returns:
        nn.Module: Initialized model
    """
    if model_type.lower() == 'lstm':
        return LSTMModel(input_size=input_size, **kwargs)
    elif model_type.lower() == 'attention_lstm':
        return AttentionLSTM(input_size=input_size, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Supported types: 'lstm', 'attention_lstm'")

def main():
    """Test the LSTM model with sample data."""
    # Model parameters
    input_size = 130  # Number of features in your dataset
    hidden_size = 64
    num_layers = 2
    dropout = 0.2
    output_size = 1
    sequence_length = 30
    batch_size = 32
    
    print("🧪 Testing LSTM Model...")
    
    # Create model
    model = LSTMModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        output_size=output_size
    )
    
    # Print model summary
    summary = model.get_model_summary()
    print(f"📊 Model Summary:")
    for key, value in summary.items():
        print(f"   {key}: {value}")
    
    # Create sample input
    sample_input = torch.randn(batch_size, sequence_length, input_size)
    print(f"\n📥 Sample input shape: {sample_input.shape}")
    
    # Forward pass
    model.eval()
    with torch.no_grad():
        output, hidden = model(sample_input)
        print(f"📤 Output shape: {output.shape}")
        print(f"🔒 Hidden state shape: {hidden[0].shape}")
        print(f"🔒 Cell state shape: {hidden[1].shape}")
    
    print("\n✅ LSTM model test completed successfully!")
    
    # Test attention LSTM
    print("\n🧪 Testing Attention LSTM Model...")
    attention_model = AttentionLSTM(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        output_size=output_size
    )
    
    with torch.no_grad():
        output, hidden, attention = attention_model(sample_input)
        print(f"📤 Output shape: {output.shape}")
        print(f"👁️ Attention weights shape: {attention.shape}")
    
    print("\n✅ Attention LSTM model test completed successfully!")

if __name__ == "__main__":
    main()
