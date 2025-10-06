#!/usr/bin/env python3
"""
Enhanced Training Script for Hybrid Deep Learning Models
Trains LSTM, CNN+LSTM, and Transformer models with consistent hyperparameters
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import time
from datetime import datetime
import glob
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from dataset_lstm import StockDataProcessor
from model_factory import create_model, get_model_config, get_all_model_types

class HybridModelTrainer:
    """
    Enhanced trainer for multiple deep learning architectures.
    Maintains consistent training parameters across all models.
    """
    
    def __init__(self, model_type, train_loader, val_loader, device='auto', 
                 learning_rate=0.001, weight_decay=1e-5, model_config=None):
        """
        Initialize the hybrid model trainer.
        
        Args:
            model_type (str): Type of model to train
            train_loader (DataLoader): Training data loader
            val_loader (DataLoader): Validation data loader
            device (str): Device to use for training
            learning_rate (float): Learning rate for optimizer
            weight_decay (float): Weight decay for optimizer
            model_config (dict): Model configuration parameters
        """
        self.model_type = model_type
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.model_config = model_config or {}
        
        # Device setup
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🚀 Using device: {self.device}")
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        
        # Create model
        self._create_model()
        
        # Setup training components
        self._setup_training_components()
        
    def _create_model(self):
        """Create the model based on model type."""
        # Get input size from the first batch
        sample_features, _ = next(iter(self.train_loader))
        input_size = sample_features.shape[-1]
        
        print(f"📊 Creating {self.model_type.upper()} model with {input_size} input features...")
        
        # Get default config and merge with custom config
        default_config = get_model_config(self.model_type, input_size)
        config = {**default_config, **self.model_config}
        
        print(f"🔧 Model configuration: {config}")
        
        # Create model
        self.model = create_model(input_size, self.model_type, **config)
        self.model.to(self.device)
        
        # Print model summary
        if hasattr(self.model, 'get_model_summary'):
            summary = self.model.get_model_summary()
            print(f"📋 Model Summary:")
            for key, value in summary.items():
                print(f"   {key}: {value}")
        
        print(f"✅ Model created successfully with {self.model.count_parameters():,} parameters")
    
    def _setup_training_components(self):
        """Setup optimizer, loss function, and scheduler."""
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        
        print(f"🔧 Training components configured:")
        print(f"   Loss: {type(self.criterion).__name__}")
        print(f"   Optimizer: {type(self.optimizer).__name__} (lr={self.learning_rate})")
        print(f"   Scheduler: {type(self.scheduler).__name__}")
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_idx, (features, targets) in enumerate(self.train_loader):
            features = features.to(self.device)
            targets = targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            if self.model_type in ['lstm', 'attention_lstm', 'cnn_lstm']:
                outputs, _ = self.model(features)
            else:  # Transformer models
                outputs = self.model(features)
            
            # Compute loss
            loss = self.criterion(outputs.squeeze(), targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Update weights
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Progress update
            if (batch_idx + 1) % 10 == 0:
                print(f"   Batch {batch_idx + 1}/{len(self.train_loader)}, Loss: {loss.item():.6f}")
        
        return total_loss / num_batches
    
    def validate_epoch(self):
        """Validate for one epoch."""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for features, targets in self.val_loader:
                features = features.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                if self.model_type in ['lstm', 'attention_lstm', 'cnn_lstm']:
                    outputs, _ = self.model(features)
                else:  # Transformer models
                    outputs = self.model(features)
                
                # Compute loss
                loss = self.criterion(outputs.squeeze(), targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train(self, max_epochs=100, patience=20, save_dir='hybrid_model_checkpoints'):
        """
        Main training loop with early stopping.
        
        Args:
            max_epochs (int): Maximum number of training epochs
            patience (int): Number of epochs to wait before early stopping
            save_dir (str): Directory to save model checkpoints
            
        Returns:
            dict: Training results and history
        """
        print(f"\n🚀 Starting training for {self.model_type.upper()} model...")
        print(f"📅 Max epochs: {max_epochs}, Patience: {patience}")
        print(f"💾 Checkpoints will be saved to: {save_dir}")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        start_time = time.time()
        
        for epoch in range(max_epochs):
            epoch_start_time = time.time()
            
            # Training phase
            train_loss = self.train_epoch()
            
            # Validation phase
            val_loss = self.validate_epoch()
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record history
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.learning_rates.append(current_lr)
            
            # Epoch summary
            epoch_time = time.time() - epoch_start_time
            print(f"\n📊 Epoch {epoch + 1}/{max_epochs} ({epoch_time:.2f}s)")
            print(f"   Train Loss: {train_loss:.6f}")
            print(f"   Val Loss: {val_loss:.6f}")
            print(f"   Learning Rate: {current_lr:.6f}")
            
            # Check for best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0
                print(f"   🏆 New best validation loss: {val_loss:.6f}")
                
                # Save best model
                best_model_path = os.path.join(save_dir, f'best_{self.model_type}_model.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.best_model_state,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'model_config': self.model_config,
                    'model_type': self.model_type
                }, best_model_path)
                print(f"   💾 Best model saved to: {best_model_path}")
            else:
                self.patience_counter += 1
                print(f"   ⏳ Patience counter: {self.patience_counter}/{patience}")
            
            # Early stopping check
            if self.patience_counter >= patience:
                print(f"\n🛑 Early stopping triggered after {epoch + 1} epochs")
                break
        
        # Training completed
        total_time = time.time() - start_time
        print(f"\n✅ Training completed in {total_time:.2f} seconds")
        print(f"🏆 Best validation loss: {self.best_val_loss:.6f}")
        print(f"📚 Final epoch: {epoch + 1}")
        
        # Save training history
        self.save_training_history(save_dir)
        
        # Plot training curves
        self.plot_training_curves(save_dir)
        
        return {
            'model_type': self.model_type,
            'best_val_loss': self.best_val_loss,
            'final_epoch': epoch + 1,
            'total_time': total_time,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates
        }
    
    def save_training_history(self, save_dir):
        """Save training history to JSON file."""
        history = {
            'model_type': self.model_type,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'best_val_loss': self.best_val_loss,
            'training_completed_at': datetime.now().isoformat()
        }
        
        history_path = os.path.join(save_dir, f'{self.model_type}_training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"📋 Training history saved to: {history_path}")
    
    def plot_training_curves(self, save_dir):
        """Plot and save training curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss curves
        epochs = range(1, len(self.train_losses) + 1)
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_title(f'{self.model_type.upper()} - Training vs Validation Loss', fontsize=14)
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss (MSE)', fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        
        # Learning rate curve
        ax2.plot(epochs, self.learning_rates, 'g-', label='Learning Rate', linewidth=2)
        ax2.set_title(f'{self.model_type.upper()} - Learning Rate Schedule', fontsize=14)
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Learning Rate', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_dir, f'{self.model_type}_training_curves.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Training curves saved to: {plot_path}")
        
        plt.close()

def train_all_models(data_processor, model_types=None, **trainer_kwargs):
    """
    Train multiple models with the same dataset and hyperparameters.
    
    Args:
        data_processor (StockDataProcessor): Data processor instance
        model_types (list): List of model types to train
        **trainer_kwargs: Additional arguments for trainer initialization
        
    Returns:
        dict: Results for all trained models
    """
    if model_types is None:
        model_types = get_all_model_types()
    
    print("🏭 HYBRID MODEL TRAINING PIPELINE")
    print("=" * 60)
    print(f"📊 Training {len(model_types)} models: {', '.join(model_types)}")
    print(f"🔧 Trainer configuration: {trainer_kwargs}")
    
    # Get dataloaders
    dataloaders = data_processor.get_dataloaders(batch_size=32)
    
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"🚀 TRAINING {model_type.upper()}")
        print(f"{'='*60}")
        
        try:
            # Create trainer
            trainer = HybridModelTrainer(
                model_type=model_type,
                train_loader=dataloaders['train'],
                val_loader=dataloaders['val'],
                **trainer_kwargs
            )
            
            # Train model
            result = trainer.train(
                max_epochs=100,
                patience=20,
                save_dir=f'hybrid_model_checkpoints/{model_type}'
            )
            
            results[model_type] = result
            print(f"✅ {model_type.upper()} training completed successfully!")
            
        except Exception as e:
            print(f"❌ Error training {model_type}: {e}")
            results[model_type] = {'error': str(e)}
    
    return results

def main():
    """Main function to demonstrate hybrid model training."""
    print("🧪 HYBRID MODEL TRAINING DEMONSTRATION")
    print("=" * 50)
    
    # Find the latest processed dataset
    data_files = glob.glob('final_processed_data/final_processed_dataset_*.csv')
    
    if not data_files:
        print("❌ No processed dataset found! Please run the preprocessing pipeline first.")
        return
    
    latest_file = max(data_files, key=os.path.getctime)
    print(f"📁 Found dataset: {latest_file}")
    
    # Create data processor
    processor = StockDataProcessor(
        csv_path=latest_file,
        target_col='Close',
        sequence_length=30
    )
    
    try:
        # Load and preprocess data
        datasets = processor.load_and_preprocess()
        print("✅ Data loaded and preprocessed successfully")
        
        # Train all models
        results = train_all_models(
            processor,
            model_types=['lstm', 'cnn_lstm', 'lightweight_transformer'],
            learning_rate=0.001,
            weight_decay=1e-5
        )
        
        # Print summary
        print("\n" + "="*60)
        print("🏆 TRAINING SUMMARY")
        print("="*60)
        
        for model_type, result in results.items():
            if 'error' in result:
                print(f"❌ {model_type.upper()}: {result['error']}")
            else:
                print(f"✅ {model_type.upper()}:")
                print(f"   Best Val Loss: {result['best_val_loss']:.6f}")
                print(f"   Final Epoch: {result['final_epoch']}")
                print(f"   Training Time: {result['total_time']:.2f}s")
        
        print("\n🎉 Hybrid model training pipeline completed!")
        
    except Exception as e:
        print(f"❌ Error during training: {e}")

if __name__ == "__main__":
    main()
