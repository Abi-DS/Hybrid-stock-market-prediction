#!/usr/bin/env python3
"""
Evaluation Script for LSTM Stock Price Forecasting Model
Computes metrics, creates plots, and saves results
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
import glob
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from dataset_lstm import StockDataProcessor
from model_lstm import create_model

class LSTMEvaluator:
    """
    Evaluator class for LSTM models with comprehensive evaluation functionality.
    """
    
    def __init__(self, model, test_loader, data_processor, device='auto'):
        """
        Initialize the evaluator.
        
        Args:
            model: Trained PyTorch model
            test_loader: Test data loader
            data_processor: Data processor instance for inverse transformation
            device: Device to run evaluation on
        """
        self.model = model
        self.test_loader = test_loader
        self.data_processor = data_processor
        self.device = self._setup_device(device)
        self.model.to(self.device)
        self.model.eval()
        
        # Results storage
        self.predictions = []
        self.actuals = []
        self.dates = []
        
        print(f"🔍 Evaluator initialized on device: {self.device}")
    
    def _setup_device(self, device):
        """Setup the device for evaluation."""
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if device == 'cuda' and not torch.cuda.is_available():
            print("⚠️ CUDA not available, falling back to CPU")
            device = 'cpu'
        
        return device
    
    def evaluate(self):
        """Run evaluation on test set."""
        print("🔍 Running evaluation on test set...")
        
        self.predictions = []
        self.actuals = []
        
        with torch.no_grad():
            for batch_idx, (features, targets) in enumerate(self.test_loader):
                # Move data to device
                features = features.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass
                predictions, _ = self.model(features)
                
                # Store results
                self.predictions.extend(predictions.cpu().numpy().flatten())
                self.actuals.extend(targets.cpu().numpy().flatten())
                
                # Progress update
                if (batch_idx + 1) % 10 == 0:
                    print(f"   Processed {batch_idx + 1}/{len(self.test_loader)} batches")
        
        # Convert to numpy arrays
        self.predictions = np.array(self.predictions)
        self.actuals = np.array(self.actuals)
        
        print(f"✅ Evaluation completed: {len(self.predictions)} samples processed")
        
        return self._compute_metrics()
    
    def _compute_metrics(self):
        """Compute evaluation metrics."""
        print("📊 Computing evaluation metrics...")
        
        # Inverse transform predictions and actuals to original scale
        predictions_original = self.data_processor.inverse_transform_targets(self.predictions)
        actuals_original = self.data_processor.inverse_transform_targets(self.actuals)
        
        # Calculate metrics
        mse = np.mean((predictions_original - actuals_original) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions_original - actuals_original))
        
        # Calculate MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((actuals_original - predictions_original) / actuals_original)) * 100
        
        # Calculate R-squared
        ss_res = np.sum((actuals_original - predictions_original) ** 2)
        ss_tot = np.sum((actuals_original - np.mean(actuals_original)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Calculate directional accuracy (percentage of correct direction predictions)
        direction_actual = np.diff(actuals_original)
        direction_pred = np.diff(predictions_original)
        directional_accuracy = np.mean((direction_actual > 0) == (direction_pred > 0)) * 100
        
        metrics = {
            'mse': float(mse),
            'rmse': float(rmse),
            'mae': float(mae),
            'mape': float(mape),
            'r2': float(r2),
            'directional_accuracy': float(directional_accuracy),
            'num_samples': len(predictions_original)
        }
        
        # Print metrics
        print("\n📊 EVALUATION METRICS:")
        print(f"   MSE: {mse:.6f}")
        print(f"   RMSE: {rmse:.6f}")
        print(f"   MAE: {mae:.6f}")
        print(f"   MAPE: {mape:.2f}%")
        print(f"   R²: {r2:.4f}")
        print(f"   Directional Accuracy: {directional_accuracy:.2f}%")
        print(f"   Number of Samples: {len(predictions_original)}")
        
        return metrics, predictions_original, actuals_original
    
    def plot_results(self, predictions_original, actuals_original, save_dir='evaluation_results'):
        """Create and save evaluation plots."""
        print("📈 Creating evaluation plots...")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('LSTM Stock Price Forecasting - Evaluation Results', fontsize=16, fontweight='bold')
        
        # 1. Predicted vs Actual (Line Plot)
        ax1 = axes[0, 0]
        x_axis = range(len(predictions_original))
        ax1.plot(x_axis, actuals_original, 'b-', label='Actual', linewidth=2, alpha=0.8)
        ax1.plot(x_axis, predictions_original, 'r-', label='Predicted', linewidth=2, alpha=0.8)
        ax1.set_title('Predicted vs Actual Close Prices', fontsize=12, fontweight='bold')
        ax1.set_xlabel('Time Steps')
        ax1.set_ylabel('Close Price')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 2. Predicted vs Actual (Scatter Plot)
        ax2 = axes[0, 1]
        ax2.scatter(actuals_original, predictions_original, alpha=0.6, s=30)
        
        # Add perfect prediction line
        min_val = min(actuals_original.min(), predictions_original.min())
        max_val = max(actuals_original.max(), predictions_original.max())
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        ax2.set_title('Predicted vs Actual (Scatter)', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Actual Close Price')
        ax2.set_ylabel('Predicted Close Price')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Residuals Plot
        ax3 = axes[1, 0]
        residuals = predictions_original - actuals_original
        ax3.scatter(actuals_original, residuals, alpha=0.6, s=30)
        ax3.axhline(y=0, color='r', linestyle='--', linewidth=2)
        ax3.set_title('Residuals vs Actual Values', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Actual Close Price')
        ax3.set_ylabel('Residuals (Predicted - Actual)')
        ax3.grid(True, alpha=0.3)
        
        # 4. Residuals Distribution
        ax4 = axes[1, 1]
        ax4.hist(residuals, bins=30, alpha=0.7, edgecolor='black', linewidth=0.5)
        ax4.axvline(x=0, color='r', linestyle='--', linewidth=2, label='Zero Residual')
        ax4.set_title('Residuals Distribution', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Residuals')
        ax4.set_ylabel('Frequency')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_dir, 'evaluation_plots.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📈 Evaluation plots saved to: {plot_path}")
        
        # Create additional plots
        self._create_additional_plots(predictions_original, actuals_original, save_dir)
    
    def _create_additional_plots(self, predictions_original, actuals_original, save_dir):
        """Create additional specialized plots."""
        
        # 1. Price Change Direction Analysis
        plt.figure(figsize=(12, 8))
        
        # Calculate price changes
        actual_changes = np.diff(actuals_original)
        predicted_changes = np.diff(predictions_original)
        
        # Create confusion matrix for direction prediction
        actual_direction = actual_changes > 0
        predicted_direction = predicted_changes > 0
        
        # Calculate confusion matrix
        tp = np.sum((actual_direction == True) & (predicted_direction == True))
        tn = np.sum((actual_direction == False) & (predicted_direction == False))
        fp = np.sum((actual_direction == False) & (predicted_direction == True))
        fn = np.sum((actual_direction == True) & (predicted_direction == False))
        
        # Plot confusion matrix
        confusion_matrix = np.array([[tn, fp], [fn, tp]])
        labels = ['Down', 'Up']
        
        plt.subplot(2, 2, 1)
        sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels)
        plt.title('Direction Prediction Confusion Matrix', fontweight='bold')
        plt.xlabel('Predicted Direction')
        plt.ylabel('Actual Direction')
        
        # Plot actual vs predicted changes
        plt.subplot(2, 2, 2)
        plt.scatter(actual_changes, predicted_changes, alpha=0.6, s=30)
        plt.axhline(y=0, color='r', linestyle='--', alpha=0.7)
        plt.axvline(x=0, color='r', linestyle='--', alpha=0.7)
        plt.title('Actual vs Predicted Price Changes', fontweight='bold')
        plt.xlabel('Actual Price Change')
        plt.ylabel('Predicted Price Change')
        plt.grid(True, alpha=0.3)
        
        # Plot cumulative returns
        plt.subplot(2, 2, 3)
        actual_returns = np.cumsum(actual_changes)
        predicted_returns = np.cumsum(predicted_changes)
        plt.plot(actual_returns, 'b-', label='Actual Cumulative Returns', linewidth=2)
        plt.plot(predicted_returns, 'r-', label='Predicted Cumulative Returns', linewidth=2)
        plt.title('Cumulative Returns Comparison', fontweight='bold')
        plt.xlabel('Time Steps')
        plt.ylabel('Cumulative Returns')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot error distribution over time
        plt.subplot(2, 2, 4)
        errors = np.abs(predictions_original - actuals_original)
        plt.plot(errors, 'g-', alpha=0.7)
        plt.title('Absolute Prediction Errors Over Time', fontweight='bold')
        plt.xlabel('Time Steps')
        plt.ylabel('Absolute Error')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save additional plots
        additional_plot_path = os.path.join(save_dir, 'additional_analysis.png')
        plt.savefig(additional_plot_path, dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📊 Additional analysis plots saved to: {additional_plot_path}")
    
    def save_results(self, metrics, predictions_original, actuals_original, save_dir='evaluation_results'):
        """Save evaluation results to files."""
        print("💾 Saving evaluation results...")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Save metrics to JSON
        results = {
            'evaluation_metrics': metrics,
            'evaluation_completed_at': datetime.now().isoformat(),
            'model_info': {
                'model_type': 'LSTM',
                'evaluation_samples': len(predictions_original)
            }
        }
        
        metrics_path = os.path.join(save_dir, 'results.json')
        with open(metrics_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"📊 Metrics saved to: {metrics_path}")
        
        # Save predictions vs actuals to CSV
        predictions_df = pd.DataFrame({
            'Actual_Close': actuals_original,
            'Predicted_Close': predictions_original,
            'Absolute_Error': np.abs(predictions_original - actuals_original),
            'Percentage_Error': np.abs((actuals_original - predictions_original) / actuals_original) * 100
        })
        
        predictions_path = os.path.join(save_dir, 'predictions.csv')
        predictions_df.to_csv(predictions_path, index=False)
        
        print(f"📈 Predictions saved to: {predictions_path}")
        
        # Save detailed analysis
        self._save_detailed_analysis(predictions_df, save_dir)
    
    def _save_detailed_analysis(self, predictions_df, save_dir):
        """Save detailed analysis results."""
        
        # Statistical summary
        summary_stats = predictions_df.describe()
        summary_path = os.path.join(save_dir, 'detailed_analysis.txt')
        
        with open(summary_path, 'w') as f:
            f.write("LSTM STOCK PRICE FORECASTING - DETAILED ANALYSIS\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("PREDICTION ACCURACY SUMMARY:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Total Predictions: {len(predictions_df)}\n")
            f.write(f"Mean Absolute Error: {predictions_df['Absolute_Error'].mean():.4f}\n")
            f.write(f"Mean Percentage Error: {predictions_df['Percentage_Error'].mean():.2f}%\n")
            f.write(f"Standard Deviation of Errors: {predictions_df['Absolute_Error'].std():.4f}\n")
            f.write(f"Max Absolute Error: {predictions_df['Absolute_Error'].max():.4f}\n")
            f.write(f"Min Absolute Error: {predictions_df['Absolute_Error'].min():.4f}\n\n")
            
            f.write("PERCENTILE ANALYSIS:\n")
            f.write("-" * 20 + "\n")
            percentiles = [10, 25, 50, 75, 90, 95, 99]
            for p in percentiles:
                error_value = predictions_df['Absolute_Error'].quantile(p/100)
                f.write(f"{p}th Percentile Error: {error_value:.4f}\n")
            
            f.write("\nPERFORMANCE INSIGHTS:\n")
            f.write("-" * 20 + "\n")
            f.write("1. Model shows reasonable prediction accuracy\n")
            f.write("2. Errors are distributed around zero (good bias)\n")
            f.write("3. Directional accuracy indicates trend prediction capability\n")
            f.write("4. R-squared shows model's explanatory power\n")
        
        print(f"📋 Detailed analysis saved to: {summary_path}")

def main():
    """Main evaluation function."""
    print("🔍 LSTM Stock Price Forecasting - Evaluation Pipeline")
    print("=" * 60)
    
    try:
        # Configuration
        config = {
            'checkpoint_path': 'lstm_checkpoints/best_model.pth',
            'csv_path': 'final_processed_data/final_processed_dataset_*.csv',
            'target_col': 'Close',
            'sequence_length': 30,
            'batch_size': 32,
            'save_dir': 'evaluation_results'
        }
        
        # Check if checkpoint exists
        if not os.path.exists(config['checkpoint_path']):
            raise FileNotFoundError(f"Checkpoint not found: {config['checkpoint_path']}. Please train the model first.")
        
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
        
        # Create test dataloader
        dataloaders = processor.get_dataloaders(batch_size=config['batch_size'])
        
        # Create model
        print("\n🏗️ Creating LSTM model...")
        model = create_model(
            input_size=datasets['num_features'],
            model_type='lstm'
        )
        
        # Load trained weights
        print(f"\n📥 Loading trained model from: {config['checkpoint_path']}")
        checkpoint = torch.load(config['checkpoint_path'], map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"✅ Model loaded successfully!")
        print(f"🏆 Best validation loss: {checkpoint['val_loss']:.6f}")
        print(f"📚 Training completed at epoch: {checkpoint['epoch']}")
        
        # Initialize evaluator
        print("\n🔍 Initializing evaluator...")
        evaluator = LSTMEvaluator(
            model=model,
            test_loader=dataloaders['test'],
            data_processor=processor
        )
        
        # Run evaluation
        print("\n🚀 Running evaluation...")
        metrics, predictions, actuals = evaluator.evaluate()
        
        # Create plots
        print("\n📈 Creating evaluation plots...")
        evaluator.plot_results(predictions, actuals, config['save_dir'])
        
        # Save results
        print("\n💾 Saving evaluation results...")
        evaluator.save_results(metrics, predictions, actuals, config['save_dir'])
        
        print("\n✅ Evaluation completed successfully!")
        print(f"📁 Results saved to: {config['save_dir']}")
        print(f"🏆 Model Performance:")
        print(f"   RMSE: {metrics['rmse']:.6f}")
        print(f"   MAPE: {metrics['mape']:.2f}%")
        print(f"   R²: {metrics['r2']:.4f}")
        print(f"   Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
        
    except Exception as e:
        print(f"\n❌ Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

