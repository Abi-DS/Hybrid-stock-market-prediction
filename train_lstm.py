#!/usr/bin/env python3
"""
Training Script for LSTM Stock Price Forecasting Model
Includes training loop, validation, early stopping, and checkpoint saving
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
from model_lstm import create_model

class LSTMTrainer:
    """
    Trainer class for LSTM models with comprehensive training functionality.
    """
    
    def __init__(self, model, train_loader, val_loader, device='auto', 
                 learning_rate=0.001, weight_decay=1e-5):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on ('auto', 'cpu', 'cuda')
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = self._setup_device(device)
        self.model.to(self.device)
        
        # Training components
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(
            self.model.parameters(), 
            lr=learning_rate, 
            weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10
        )
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.learning_rates = []
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        
        print(f"🚀 Trainer initialized on device: {self.device}")
        print(f"📊 Model parameters: {self.model.count_parameters():,}")
    
    def _setup_device(self, device):
        """Setup the device for training."""
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if device == 'cuda' and not torch.cuda.is_available():
            print("⚠️ CUDA not available, falling back to CPU")
            device = 'cpu'
        
        return device
    
    def train_epoch(self):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        for batch_idx, (features, targets) in enumerate(self.train_loader):
            # Move data to device
            features = features.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions, _ = self.model(features)
            loss = self.criterion(predictions.squeeze(), targets)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # Progress update every 10 batches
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
                # Move data to device
                features = features.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                predictions, _ = self.model(features)
                loss = self.criterion(predictions.squeeze(), targets)
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train(self, num_epochs, patience=20, save_dir='checkpoints'):
        """
        Main training loop with early stopping.
        
        Args:
            num_epochs: Maximum number of training epochs
            patience: Number of epochs to wait for improvement
            save_dir: Directory to save checkpoints
        """
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"🎯 Starting training for {num_epochs} epochs...")
        print(f"⏰ Early stopping patience: {patience} epochs")
        print(f"💾 Checkpoints will be saved to: {save_dir}")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            epoch_start_time = time.time()
            
            # Training phase
            print(f"\n📚 Epoch {epoch + 1}/{num_epochs}")
            print("   Training...")
            train_loss = self.train_epoch()
            
            # Validation phase
            print("   Validating...")
            val_loss = self.validate_epoch()
            
            # Learning rate scheduling
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.learning_rates.append(current_lr)
            
            # Calculate epoch time
            epoch_time = time.time() - epoch_start_time
            
            # Print epoch summary
            print(f"   ✅ Epoch {epoch + 1} completed in {epoch_time:.2f}s")
            print(f"   📊 Train Loss: {train_loss:.6f}")
            print(f"   📊 Val Loss: {val_loss:.6f}")
            print(f"   📊 Learning Rate: {current_lr:.6f}")
            
            # Check for best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = self.model.state_dict().copy()
                self.patience_counter = 0
                
                # Save best model
                best_model_path = os.path.join(save_dir, 'best_model.pth')
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': self.best_model_state,
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'val_loss': val_loss,
                    'train_loss': train_loss,
                    'model_config': self.model.get_model_summary()
                }, best_model_path)
                
                print(f"   🏆 New best model saved! Val Loss: {val_loss:.6f}")
            else:
                self.patience_counter += 1
                print(f"   ⏳ No improvement for {self.patience_counter} epochs")
            
            # Early stopping check
            if self.patience_counter >= patience:
                print(f"\n🛑 Early stopping triggered after {patience} epochs without improvement")
                break
        
        # Training completed
        total_time = time.time() - start_time
        print(f"\n🎉 Training completed in {total_time:.2f}s ({total_time/60:.2f} minutes)")
        print(f"🏆 Best validation loss: {self.best_val_loss:.6f}")
        
        # Save training history
        self.save_training_history(save_dir)
        
        # Plot training curves
        self.plot_training_curves(save_dir)
        
        return {
            'best_val_loss': self.best_val_loss,
            'final_epoch': epoch + 1,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates
        }
    
    def save_training_history(self, save_dir):
        """Save training history to JSON file."""
        history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'learning_rates': self.learning_rates,
            'best_val_loss': self.best_val_loss,
            'training_completed_at': datetime.now().isoformat()
        }
        
        history_path = os.path.join(save_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        
        print(f"📊 Training history saved to: {history_path}")
    
    def plot_training_curves(self, save_dir):
        """Plot and save training curves."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Loss curves
        epochs = range(1, len(self.train_losses) + 1)
        ax1.plot(epochs, self.train_losses, 'b-', label='Training Loss', linewidth=2)
        ax1.plot(epochs, self.val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss (MSE)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Learning rate curve
        ax2.plot(epochs, self.learning_rates, 'g-', label='Learning Rate', linewidth=2)
        ax2.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Learning Rate')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_yscale('log')
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_dir, 'training_curves.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Training curves saved to: {plot_path}")
    
    def load_best_model(self, checkpoint_path):
        """Load the best model from checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Best model loaded from: {checkpoint_path}")
        print(f"🏆 Best validation loss: {checkpoint['val_loss']:.6f}")

def main():
    """Main training function."""
    # Configuration
    config = {
        'csv_path': 'final_processed_data/final_processed_dataset_*.csv',
        'target_col': 'Close',
        'sequence_length': 30,
        'batch_size': 32,
        'hidden_size': 64,
        'num_layers': 2,
        'dropout': 0.2,
        'learning_rate': 0.001,
        'weight_decay': 1e-5,
        'num_epochs': 100,
        'patience': 20,
        'save_dir': 'lstm_checkpoints'
    }
    
    print("🚀 LSTM Stock Price Forecasting - Training Pipeline")
    print("=" * 60)
    
    try:
        # Find the latest processed dataset
        data_files = glob.glob(config['csv_path'])
        if not data_files:
            raise FileNotFoundError("No processed dataset found. Please run the preprocessing pipeline first.")
        
        latest_file = max(data_files, key=os.path.getctime)
        print(f"📁 Using dataset: {latest_file}")
        
        # Initialize data processor
        print("\n📊 Initializing data processor...")
        processor = StockDataProcessor(
            csv_path=latest_file,
            target_col=config['target_col'],
            sequence_length=config['sequence_length']
        )
        
        # Load and preprocess data
        datasets = processor.load_and_preprocess()
        
        # Create dataloaders
        dataloaders = processor.get_dataloaders(batch_size=config['batch_size'])
        
        # Create model
        print("\n🏗️ Creating LSTM model...")
        model = create_model(
            input_size=datasets['num_features'],
            model_type='lstm',
            hidden_size=config['hidden_size'],
            num_layers=config['num_layers'],
            dropout=config['dropout']
        )
        
        # Print model summary
        summary = model.get_model_summary()
        print(f"📊 Model Summary:")
        for key, value in summary.items():
            print(f"   {key}: {value}")
        
        # Initialize trainer
        print("\n🎯 Initializing trainer...")
        trainer = LSTMTrainer(
            model=model,
            train_loader=dataloaders['train'],
            val_loader=dataloaders['validation'],
            learning_rate=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Start training
        print("\n🔥 Starting training...")
        training_results = trainer.train(
            num_epochs=config['num_epochs'],
            patience=config['patience'],
            save_dir=config['save_dir']
        )
        
        print("\n✅ Training completed successfully!")
        print(f"🏆 Best validation loss: {training_results['best_val_loss']:.6f}")
        print(f"📁 Checkpoints saved to: {config['save_dir']}")
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
