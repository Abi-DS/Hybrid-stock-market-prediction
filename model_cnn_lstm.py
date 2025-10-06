#!/usr/bin/env python3
"""
CNN+LSTM Hybrid Model for Stock Price Forecasting
Combines 1D convolutions for local pattern extraction with LSTM for sequence modeling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class CNNLSTMModel(nn.Module):
    """
    CNN+LSTM hybrid model for stock price forecasting.
    
    Architecture:
    - 1D CNN layers for local pattern extraction
    - LSTM layers for sequence modeling
    - Fully connected layers for final prediction
    """
    
    def __init__(self, input_size, hidden_size=64, num_layers=2, 
                 dropout=0.2, output_size=1, num_filters=32, 
                 kernel_sizes=[3, 5, 7], bidirectional=False):
        """
        Initialize the CNN+LSTM hybrid model.
        
        Args:
            input_size (int): Number of input features
            hidden_size (int): Number of hidden units in LSTM layers
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout rate for regularization
            output_size (int): Number of output values (default: 1 for next-day close)
            num_filters (int): Number of CNN filters
            kernel_sizes (list): List of kernel sizes for CNN layers
            bidirectional (bool): Whether to use bidirectional LSTM
        """
        super(CNNLSTMModel, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_size = output_size
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
        self.bidirectional = bidirectional
        
        # Calculate LSTM output size
        lstm_output_size = hidden_size * 2 if bidirectional else hidden_size
        
        # 1D CNN layers for feature extraction
        self.conv_layers = nn.ModuleList()
        for kernel_size in kernel_sizes:
            conv_layer = nn.Sequential(
                nn.Conv1d(input_size, num_filters, kernel_size, padding=kernel_size//2),
                nn.BatchNorm1d(num_filters),
                nn.ReLU(),
                nn.Dropout(dropout)
            )
            self.conv_layers.append(conv_layer)
        
        # Combine CNN outputs
        total_filters = len(kernel_sizes) * num_filters
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=total_filters,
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
        batch_size, seq_len, input_features = x.size()
        
        # Reshape for CNN: (batch_size, input_size, sequence_length)
        x = x.transpose(1, 2)
        
        # Apply CNN layers for feature extraction
        conv_outputs = []
        for conv_layer in self.conv_layers:
            conv_out = conv_layer(x)  # (batch_size, num_filters, sequence_length)
            conv_outputs.append(conv_out)
        
        # Concatenate CNN outputs along feature dimension
        # (batch_size, total_filters, sequence_length)
        cnn_output = torch.cat(conv_outputs, dim=1)
        
        # Transpose back to (batch_size, sequence_length, total_filters)
        cnn_output = cnn_output.transpose(1, 2)
        
        # Initialize hidden state if not provided
        if hidden is None:
            device = x.device
            num_directions = 2 if self.bidirectional else 1
            h0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
            c0 = torch.zeros(self.num_layers * num_directions, batch_size, self.hidden_size).to(device)
            hidden = (h0, c0)
        
        # LSTM forward pass
        lstm_out, hidden = self.lstm(cnn_output, hidden)
        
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
            'model_type': 'CNN+LSTM',
            'input_size': self.input_size,
            'hidden_size': self.hidden_size,
            'num_layers': self.num_layers,
            'dropout': self.dropout,
            'output_size': self.output_size,
            'num_filters': self.num_filters,
            'kernel_sizes': self.kernel_sizes,
            'bidirectional': self.bidirectional,
            'total_parameters': self.count_parameters(),
            'lstm_parameters': sum(p.numel() for name, p in self.named_parameters() if 'lstm' in name and p.requires_grad),
            'cnn_parameters': sum(p.numel() for name, p in self.named_parameters() if 'conv' in name and p.requires_grad),
            'fc_parameters': sum(p.numel() for name, p in self.named_parameters() if 'fc' in name and p.requires_grad)
        }
        return summary

def create_cnn_lstm_model(input_size, **kwargs):
    """
    Factory function to create CNN+LSTM model.
    
    Args:
        input_size (int): Number of input features
        **kwargs: Additional arguments for model initialization
        
    Returns:
        CNNLSTMModel: Initialized CNN+LSTM model
    """
    return CNNLSTMModel(input_size=input_size, **kwargs)

def main():
    """Test the CNN+LSTM model with sample data."""
    # Model parameters
    input_size = 130  # Number of features in your dataset
    hidden_size = 64
    num_layers = 2
    dropout = 0.2
    output_size = 1
    sequence_length = 30
    batch_size = 32
    
    print("🧪 Testing CNN+LSTM Hybrid Model...")
    
    # Create model
    model = CNNLSTMModel(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
        output_size=output_size,
        num_filters=32,
        kernel_sizes=[3, 5, 7]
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
    
    print("\n✅ CNN+LSTM model test completed successfully!")

if __name__ == "__main__":
    main()
