#!/usr/bin/env python3
"""
Custom PyTorch Dataset and DataLoader for Stock Price Forecasting
Handles sequence creation, data splitting, and normalization
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

class StockDataset(Dataset):
    """
    Custom PyTorch Dataset for stock price forecasting.
    Creates sequences of features to predict the next day's close price.
    """
    
    def __init__(self, features, targets, sequence_length=30):
        """
        Initialize the dataset.
        
        Args:
            features (torch.Tensor): Feature sequences of shape (N, sequence_length, num_features)
            targets (torch.Tensor): Target values of shape (N,)
            sequence_length (int): Length of input sequences
        """
        self.features = features
        self.targets = targets
        self.sequence_length = sequence_length
        
    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.features)
    
    def __getitem__(self, idx):
        """Get a single sample from the dataset."""
        return self.features[idx], self.targets[idx]

class StockDataProcessor:
    """
    Data processor for stock forecasting that handles:
    - Data loading and preprocessing
    - Sequence creation
    - Train/validation/test splitting
    - Normalization
    """
    
    def __init__(self, csv_path, target_col='Close', sequence_length=30, 
                 train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """
        Initialize the data processor.
        
        Args:
            csv_path (str): Path to the processed CSV file
            target_col (str): Name of the target column (default: 'Close')
            sequence_length (int): Length of input sequences (default: 30 days)
            train_ratio (float): Training set ratio (default: 0.7)
            val_ratio (float): Validation set ratio (default: 0.15)
            test_ratio (float): Test set ratio (default: 0.15)
        """
        self.csv_path = csv_path
        self.target_col = target_col
        self.sequence_length = sequence_length
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        
        # Validate ratios
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Train, validation, and test ratios must sum to 1.0"
        
        # Initialize scalers
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        
        # Data containers
        self.train_data = None
        self.val_data = None
        self.test_data = None
        
        # Statistics
        self.num_features = None
        self.feature_names = None
        
    def load_and_preprocess(self):
        """
        Load data from CSV and perform preprocessing.
        
        Returns:
            dict: Dictionary containing train, validation, and test datasets
        """
        print("📁 Loading dataset...")
        
        # Load data
        df = pd.read_csv(self.csv_path, index_col=0, parse_dates=True)
        print(f"✅ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        
        # Find target column
        target_cols = [col for col in df.columns if col.endswith(self.target_col)]
        if not target_cols:
            raise ValueError(f"No column ending with '{self.target_col}' found. Available columns: {df.columns.tolist()}")
        
        target_col = target_cols[0]  # Use first matching column
        print(f"🎯 Target column: {target_col}")
        
        # Separate features and target
        feature_cols = [col for col in df.columns if col != target_col]
        features = df[feature_cols].values.astype(np.float32)
        targets = df[target_col].values.astype(np.float32)
        
        self.num_features = features.shape[1]
        self.feature_names = feature_cols
        
        print(f"📊 Features: {self.num_features}")
        print(f"📈 Target: {target_col}")
        
        # Handle missing and infinite values
        features = self._clean_data(features)
        targets = self._clean_data(targets)
        
        # Create sequences
        print(f"🔄 Creating sequences with window size {self.sequence_length}...")
        X, y = self._create_sequences(features, targets)
        
        # Split data chronologically
        print("✂️ Splitting data chronologically...")
        train_data, val_data, test_data = self._split_data(X, y)
        
        # Create PyTorch datasets
        self.train_data = StockDataset(train_data['X'], train_data['y'], self.sequence_length)
        self.val_data = StockDataset(val_data['X'], val_data['y'], self.sequence_length)
        self.test_data = StockDataset(test_data['X'], test_data['y'], self.sequence_length)
        
        print(f"✅ Data processing complete!")
        print(f"   Train: {len(self.train_data)} samples")
        print(f"   Validation: {len(self.val_data)} samples")
        print(f"   Test: {len(self.test_data)} samples")
        
        return {
            'train': self.train_data,
            'validation': self.val_data,
            'test': self.test_data,
            'feature_names': self.feature_names,
            'num_features': self.num_features
        }
    
    def _clean_data(self, data):
        """Clean data by handling NaN and infinite values."""
        # Replace infinite values with NaN
        data = np.where(np.isinf(data), np.nan, data)
        
        # Forward fill NaN values
        df_temp = pd.DataFrame(data)
        df_temp = df_temp.fillna(method='ffill')
        
        # Backward fill remaining NaN values
        df_temp = df_temp.fillna(method='bfill')
        
        # If still have NaN values, fill with 0
        data = df_temp.fillna(0).values
        
        return data
    
    def _create_sequences(self, features, targets):
        """
        Create sequences for time series forecasting.
        
        Args:
            features (np.ndarray): Feature array of shape (N, num_features)
            targets (np.ndarray): Target array of shape (N,)
            
        Returns:
            tuple: (X, y) where X has shape (N-seq_len, seq_len, num_features) and y has shape (N-seq_len,)
        """
        X, y = [], []
        
        for i in range(len(features) - self.sequence_length):
            # Input sequence: features from day i to i+sequence_length-1
            X.append(features[i:(i + self.sequence_length)])
            # Target: close price on day i+sequence_length
            y.append(targets[i + self.sequence_length])
        
        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.float32)
        
        return X, y
    
    def _split_data(self, X, y):
        """
        Split data chronologically into train, validation, and test sets.
        
        Args:
            X (np.ndarray): Feature sequences
            y (np.ndarray): Target values
            
        Returns:
            dict: Dictionary containing split datasets
        """
        total_samples = len(X)
        
        # Calculate split indices
        train_end = int(total_samples * self.train_ratio)
        val_end = int(total_samples * (self.train_ratio + self.val_ratio))
        
        # Split data
        train_X, train_y = X[:train_end], y[:train_end]
        val_X, val_y = X[train_end:val_end], y[train_end:val_end]
        test_X, test_y = X[val_end:], y[val_end:]
        
        # Normalize features
        print("📊 Normalizing features...")
        train_X_reshaped = train_X.reshape(-1, self.num_features)
        self.feature_scaler.fit(train_X_reshaped)
        
        # Apply normalization
        train_X_norm = self._normalize_features(train_X)
        val_X_norm = self._normalize_features(val_X)
        test_X_norm = self._normalize_features(test_X)
        
        # Normalize targets
        print("📈 Normalizing targets...")
        self.target_scaler.fit(train_y.reshape(-1, 1))
        
        train_y_norm = self.target_scaler.transform(train_y.reshape(-1, 1)).flatten()
        val_y_norm = self.target_scaler.transform(val_y.reshape(-1, 1)).flatten()
        test_y_norm = self.target_scaler.transform(test_y.reshape(-1, 1)).flatten()
        
        # Convert to tensors
        train_data = {
            'X': torch.FloatTensor(train_X_norm),
            'y': torch.FloatTensor(train_y_norm),
            'X_original': torch.FloatTensor(train_X),
            'y_original': torch.FloatTensor(train_y)
        }
        
        val_data = {
            'X': torch.FloatTensor(val_X_norm),
            'y': torch.FloatTensor(val_y_norm),
            'X_original': torch.FloatTensor(val_X),
            'y_original': torch.FloatTensor(val_y)
        }
        
        test_data = {
            'X': torch.FloatTensor(test_X_norm),
            'y': torch.FloatTensor(test_y_norm),
            'X_original': torch.FloatTensor(test_X),
            'y_original': torch.FloatTensor(test_y)
        }
        
        return train_data, val_data, test_data
    
    def _normalize_features(self, X):
        """Normalize feature sequences using fitted scaler."""
        original_shape = X.shape
        X_reshaped = X.reshape(-1, self.num_features)
        X_norm = self.feature_scaler.transform(X_reshaped)
        return X_norm.reshape(original_shape)
    
    def inverse_transform_targets(self, y_normalized):
        """Inverse transform normalized targets back to original scale."""
        return self.target_scaler.inverse_transform(y_normalized.reshape(-1, 1)).flatten()
    
    def get_dataloaders(self, batch_size=32, shuffle_train=True):
        """
        Create PyTorch DataLoaders for training, validation, and testing.
        
        Args:
            batch_size (int): Batch size for training
            shuffle_train (bool): Whether to shuffle training data
            
        Returns:
            dict: Dictionary containing DataLoaders
        """
        if self.train_data is None:
            raise ValueError("Data not processed yet. Call load_and_preprocess() first.")
        
        train_loader = DataLoader(
            self.train_data, 
            batch_size=batch_size, 
            shuffle=shuffle_train,
            drop_last=True
        )
        
        val_loader = DataLoader(
            self.val_data, 
            batch_size=batch_size, 
            shuffle=False,
            drop_last=False
        )
        
        test_loader = DataLoader(
            self.test_data, 
            batch_size=batch_size, 
            shuffle=False,
            drop_last=False
        )
        
        return {
            'train': train_loader,
            'validation': val_loader,
            'test': test_loader
        }

def main():
    """Test the data processor with a sample dataset."""
    # Find the latest processed dataset
    import glob
    import os
    data_files = glob.glob('final_processed_data/final_processed_dataset_*.csv')
    
    if not data_files:
        print("❌ No processed dataset found! Please run the preprocessing pipeline first.")
        print("💡 Available files in final_processed_data/:")
        try:
            all_files = os.listdir('final_processed_data/')
            for file in all_files:
                print(f"   - {file}")
        except FileNotFoundError:
            print("   Directory 'final_processed_data/' not found")
        return
    
    latest_file = max(data_files, key=os.path.getctime)
    print(f"📁 Found dataset: {latest_file}")
    
    # Example usage
    processor = StockDataProcessor(
        csv_path=latest_file,
        target_col='Close',
        sequence_length=30
    )
    
    try:
        # Load and preprocess data
        datasets = processor.load_and_preprocess()
        
        # Create dataloaders
        dataloaders = processor.get_dataloaders(batch_size=32)
        
        # Test a batch
        for batch_idx, (features, targets) in enumerate(dataloaders['train']):
            print(f"Batch {batch_idx + 1}:")
            print(f"  Features shape: {features.shape}")
            print(f"  Targets shape: {targets.shape}")
            print(f"  Features dtype: {features.dtype}")
            print(f"  Targets dtype: {targets.dtype}")
            break
            
        print("\n✅ Data processor test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        print("Make sure you have a processed dataset in the final_processed_data/ directory.")

if __name__ == "__main__":
    main()
