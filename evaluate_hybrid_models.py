#!/usr/bin/env python3
"""
Enhanced Evaluation Script for Hybrid Deep Learning Models
Evaluates and compares LSTM, CNN+LSTM, and Transformer models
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
from model_factory import create_model, get_model_config, get_all_model_types

class HybridModelEvaluator:
    """
    Enhanced evaluator for multiple deep learning architectures.
    Provides comprehensive comparison and analysis.
    """
    
    def __init__(self, model_type, model_path, data_processor, device='auto'):
        """
        Initialize the hybrid model evaluator.
        
        Args:
            model_type (str): Type of model to evaluate
            model_path (str): Path to the trained model checkpoint
            data_processor (StockDataProcessor): Data processor instance
            device (str): Device to use for evaluation
        """
        self.model_type = model_type
        self.model_path = model_path
        self.data_processor = data_processor
        
        # Device setup
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        # Load model
        self._load_model()
        
        # Get test data
        self._setup_test_data()
    
    def _load_model(self):
        """Load the trained model from checkpoint."""
        print(f"📥 Loading {self.model_type.upper()} model from: {self.model_path}")
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Get model configuration
        self.model_config = checkpoint.get('model_config', {})
        self.val_loss = checkpoint.get('val_loss', float('inf'))
        self.training_epoch = checkpoint.get('epoch', 0)
        
        # Create model
        input_size = self.data_processor.num_features
        self.model = create_model(input_size, self.model_type, **self.model_config)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        print(f"✅ Model loaded successfully (Epoch {self.training_epoch}, Val Loss: {self.val_loss:.6f})")
    
    def _setup_test_data(self):
        """Setup test data for evaluation."""
        # Get test dataloader
        dataloaders = self.data_processor.get_dataloaders(batch_size=32)
        self.test_loader = dataloaders['test']
        
        print(f"📊 Test data loaded: {len(self.test_loader.dataset)} samples")
    
    def run_predictions(self):
        """Run predictions on the test set."""
        print(f"🔮 Running predictions for {self.model_type.upper()}...")
        
        predictions = []
        actuals = []
        
        with torch.no_grad():
            for features, targets in self.test_loader:
                features = features.to(self.device)
                
                # Forward pass
                if self.model_type in ['lstm', 'attention_lstm', 'cnn_lstm']:
                    outputs, _ = self.model(features)
                else:  # Transformer models
                    outputs = self.model(features)
                
                # Store predictions and actuals
                pred = outputs.squeeze().cpu().numpy()
                actual = targets.numpy()
                
                predictions.extend(pred)
                actuals.extend(actual)
        
        # Convert to numpy arrays
        self.predictions = np.array(predictions)
        self.actuals = np.array(actuals)
        
        # Inverse transform if needed
        if hasattr(self.data_processor, 'inverse_transform_targets'):
            self.predictions = self.data_processor.inverse_transform_targets(self.predictions)
            self.actuals = self.data_processor.inverse_transform_targets(self.actuals)
        
        print(f"✅ Predictions completed: {len(self.predictions)} samples")
        
        return self.predictions, self.actuals
    
    def compute_metrics(self):
        """Compute comprehensive evaluation metrics."""
        if not hasattr(self, 'predictions'):
            raise ValueError("Run predictions first using run_predictions()")
        
        print(f"📊 Computing metrics for {self.model_type.upper()}...")
        
        # Basic regression metrics
        mse = np.mean((self.predictions - self.actuals) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(self.predictions - self.actuals))
        
        # Percentage metrics
        mape = np.mean(np.abs((self.actuals - self.predictions) / self.actuals)) * 100
        
        # R-squared
        ss_res = np.sum((self.actuals - self.predictions) ** 2)
        ss_tot = np.sum((self.actuals - np.mean(self.actuals)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
        
        # Directional accuracy
        pred_direction = np.diff(self.predictions) > 0
        actual_direction = np.diff(self.actuals) > 0
        directional_accuracy = np.mean(pred_direction == actual_direction) * 100
        
        # Additional metrics
        correlation = np.corrcoef(self.predictions, self.actuals)[0, 1]
        
        # Store metrics
        self.metrics = {
            'mse': mse,
            'rmse': rmse,
            'mae': mae,
            'mape': mape,
            'r2': r2,
            'directional_accuracy': directional_accuracy,
            'correlation': correlation,
            'num_samples': len(self.predictions),
            'val_loss': self.val_loss,
            'training_epoch': self.training_epoch
        }
        
        print(f"✅ Metrics computed successfully")
        return self.metrics
    
    def plot_results(self, save_dir='evaluation_results'):
        """Generate comprehensive evaluation plots."""
        if not hasattr(self, 'metrics'):
            raise ValueError("Compute metrics first using compute_metrics()")
        
        print(f"📈 Generating plots for {self.model_type.upper()}...")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle(f'{self.model_type.upper()} - Comprehensive Evaluation Results', fontsize=16)
        
        # 1. Actual vs Predicted (Line plot)
        ax1 = axes[0, 0]
        ax1.plot(self.actuals, 'b-', label='Actual', linewidth=2, alpha=0.8)
        ax1.plot(self.predictions, 'r-', label='Predicted', linewidth=2, alpha=0.8)
        ax1.set_title('Actual vs Predicted Values', fontsize=12)
        ax1.set_xlabel('Time Steps', fontsize=10)
        ax1.set_ylabel('Close Price', fontsize=10)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        
        # 2. Actual vs Predicted (Scatter plot)
        ax2 = axes[0, 1]
        ax2.scatter(self.actuals, self.predictions, alpha=0.6, color='green')
        ax2.plot([self.actuals.min(), self.actuals.max()], 
                 [self.actuals.min(), self.actuals.max()], 'r--', linewidth=2)
        ax2.set_title('Actual vs Predicted (Scatter)', fontsize=12)
        ax2.set_xlabel('Actual Values', fontsize=10)
        ax2.set_ylabel('Predicted Values', fontsize=10)
        ax2.grid(True, alpha=0.3)
        
        # 3. Residuals
        ax3 = axes[0, 2]
        residuals = self.actuals - self.predictions
        ax3.plot(residuals, 'g-', alpha=0.7)
        ax3.axhline(y=0, color='r', linestyle='--', alpha=0.8)
        ax3.set_title('Residuals Over Time', fontsize=12)
        ax3.set_xlabel('Time Steps', fontsize=10)
        ax3.set_ylabel('Residuals', fontsize=10)
        ax3.grid(True, alpha=0.3)
        
        # 4. Residuals Distribution
        ax4 = axes[1, 0]
        ax4.hist(residuals, bins=20, alpha=0.7, color='orange', edgecolor='black')
        ax4.set_title('Residuals Distribution', fontsize=12)
        ax4.set_xlabel('Residuals', fontsize=10)
        ax4.set_ylabel('Frequency', fontsize=10)
        ax4.grid(True, alpha=0.3)
        
        # 5. Prediction Errors
        ax5 = axes[1, 1]
        errors = np.abs(self.actuals - self.predictions)
        ax5.plot(errors, 'purple', alpha=0.7)
        ax5.set_title('Absolute Prediction Errors', fontsize=12)
        ax5.set_xlabel('Time Steps', fontsize=10)
        ax5.set_ylabel('Absolute Error', fontsize=10)
        ax5.grid(True, alpha=0.3)
        
        # 6. Metrics Summary
        ax6 = axes[1, 2]
        ax6.axis('off')
        metrics_text = f"""
        MODEL: {self.model_type.upper()}
        
        PERFORMANCE METRICS:
        RMSE: {self.metrics['rmse']:.6f}
        MAE: {self.metrics['mae']:.6f}
        MAPE: {self.metrics['mape']:.2f}%
        R²: {self.metrics['r2']:.4f}
        Directional Accuracy: {self.metrics['directional_accuracy']:.2f}%
        Correlation: {self.metrics['correlation']:.4f}
        
        TRAINING INFO:
        Validation Loss: {self.metrics['val_loss']:.6f}
        Training Epoch: {self.metrics['training_epoch']}
        Test Samples: {self.metrics['num_samples']}
        """
        ax6.text(0.1, 0.9, metrics_text, transform=ax6.transAxes, fontsize=10,
                verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        
        plt.tight_layout()
        
        # Save plot
        plot_path = os.path.join(save_dir, f'{self.model_type}_evaluation_plots.png')
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Evaluation plots saved to: {plot_path}")
        
        plt.close()
        
        # Create additional detailed plots
        self._create_additional_plots(save_dir)
    
    def _create_additional_plots(self, save_dir):
        """Create additional detailed analysis plots."""
        # Directional accuracy analysis
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        
        # 1. Direction prediction confusion matrix
        ax1 = axes[0]
        pred_direction = np.diff(self.predictions) > 0
        actual_direction = np.diff(self.actuals) > 0
        
        # Create confusion matrix
        from sklearn.metrics import confusion_matrix
        cm = confusion_matrix(actual_direction, pred_direction)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Down', 'Up'], yticklabels=['Down', 'Up'],
                   ax=ax1)
        ax1.set_title(f'{self.model_type.upper()} - Direction Prediction Confusion Matrix')
        ax1.set_xlabel('Predicted Direction')
        ax1.set_ylabel('Actual Direction')
        
        # 2. Cumulative returns comparison
        ax2 = axes[1]
        # Calculate cumulative returns
        actual_returns = np.diff(self.actuals) / self.actuals[:-1]
        pred_returns = np.diff(self.predictions) / self.predictions[:-1]
        
        cumulative_actual = np.cumprod(1 + actual_returns)
        cumulative_pred = np.cumprod(1 + pred_returns)
        
        ax2.plot(cumulative_actual, 'b-', label='Actual Returns', linewidth=2)
        ax2.plot(cumulative_pred, 'r-', label='Predicted Returns', linewidth=2)
        ax2.set_title(f'{self.model_type.upper()} - Cumulative Returns Comparison')
        ax2.set_xlabel('Time Steps')
        ax2.set_ylabel('Cumulative Returns')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save additional plots
        additional_plot_path = os.path.join(save_dir, f'{self.model_type}_additional_analysis.png')
        plt.savefig(additional_plot_path, dpi=300, bbox_inches='tight')
        print(f"📊 Additional analysis plots saved to: {additional_plot_path}")
        
        plt.close()
    
    def save_results(self, save_dir='evaluation_results'):
        """Save evaluation results to files."""
        if not hasattr(self, 'metrics'):
            raise ValueError("Compute metrics first using compute_metrics()")
        
        print(f"💾 Saving results for {self.model_type.upper()}...")
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Save metrics to JSON
        metrics_path = os.path.join(save_dir, f'{self.model_type}_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
        
        # Save predictions vs actuals to CSV
        predictions_df = pd.DataFrame({
            'Actual': self.actuals,
            'Predicted': self.predictions,
            'Residual': self.actuals - self.predictions,
            'Absolute_Error': np.abs(self.actuals - self.predictions)
        })
        
        predictions_path = os.path.join(save_dir, f'{self.model_type}_predictions.csv')
        predictions_df.to_csv(predictions_path, index=False)
        
        # Save detailed analysis
        self._save_detailed_analysis(save_dir)
        
        print(f"✅ Results saved to {save_dir}")
        print(f"   📊 Metrics: {metrics_path}")
        print(f"   📋 Predictions: {predictions_path}")
    
    def _save_detailed_analysis(self, save_dir):
        """Save detailed text analysis."""
        analysis_path = os.path.join(save_dir, f'{self.model_type}_detailed_analysis.txt')
        
        with open(analysis_path, 'w') as f:
            f.write(f"{self.model_type.upper()} MODEL EVALUATION ANALYSIS\n")
            f.write("=" * 60 + "\n\n")
            
            f.write("MODEL PERFORMANCE SUMMARY:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Model Type: {self.model_type.upper()}\n")
            f.write(f"Validation Loss: {self.metrics['val_loss']:.6f}\n")
            f.write(f"Training Epoch: {self.metrics['training_epoch']}\n")
            f.write(f"Test Samples: {self.metrics['num_samples']}\n\n")
            
            f.write("PREDICTION ACCURACY METRICS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"RMSE: {self.metrics['rmse']:.6f}\n")
            f.write(f"MAE: {self.metrics['mae']:.6f}\n")
            f.write(f"MAPE: {self.metrics['mape']:.2f}%\n")
            f.write(f"R² Score: {self.metrics['r2']:.4f}\n\n")
            
            f.write("TREND PREDICTION ANALYSIS:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Directional Accuracy: {self.metrics['directional_accuracy']:.2f}%\n")
            f.write(f"Correlation: {self.metrics['correlation']:.4f}\n\n")
            
            f.write("INTERPRETATION:\n")
            f.write("-" * 30 + "\n")
            if self.metrics['r2'] > 0.7:
                f.write("• Excellent prediction accuracy (R² > 0.7)\n")
            elif self.metrics['r2'] > 0.5:
                f.write("• Good prediction accuracy (R² > 0.5)\n")
            elif self.metrics['r2'] > 0.3:
                f.write("• Moderate prediction accuracy (R² > 0.3)\n")
            else:
                f.write("• Low prediction accuracy (R² ≤ 0.3)\n")
            
            if self.metrics['directional_accuracy'] > 60:
                f.write("• Strong trend prediction capability\n")
            elif self.metrics['directional_accuracy'] > 50:
                f.write("• Moderate trend prediction capability\n")
            else:
                f.write("• Weak trend prediction capability\n")
            
            f.write(f"\nOverall Assessment: The {self.model_type.upper()} model shows ")
            if self.metrics['rmse'] < 0.1:
                f.write("excellent performance with very low prediction errors.\n")
            elif self.metrics['rmse'] < 0.3:
                f.write("good performance with reasonable prediction accuracy.\n")
            else:
                f.write("moderate performance with room for improvement.\n")
        
        print(f"📋 Detailed analysis saved to: {analysis_path}")

def evaluate_all_models(data_processor, model_types=None, checkpoints_dir='hybrid_model_checkpoints'):
    """
    Evaluate multiple models and provide comprehensive comparison.
    
    Args:
        data_processor (StockDataProcessor): Data processor instance
        model_types (list): List of model types to evaluate
        checkpoints_dir (str): Directory containing model checkpoints
        
    Returns:
        dict: Evaluation results for all models
    """
    if model_types is None:
        model_types = get_all_model_types()
    
    print("🔍 HYBRID MODEL EVALUATION PIPELINE")
    print("=" * 60)
    print(f"📊 Evaluating {len(model_types)} models: {', '.join(model_types)}")
    
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"🔍 EVALUATING {model_type.upper()}")
        print(f"{'='*60}")
        
        try:
            # Find model checkpoint
            checkpoint_pattern = os.path.join(checkpoints_dir, model_type, f'best_{model_type}_model.pth')
            if not os.path.exists(checkpoint_pattern):
                print(f"❌ No checkpoint found for {model_type}")
                results[model_type] = {'error': 'Checkpoint not found'}
                continue
            
            # Create evaluator
            evaluator = HybridModelEvaluator(
                model_type=model_type,
                model_path=checkpoint_pattern,
                data_processor=data_processor
            )
            
            # Run evaluation
            predictions, actuals = evaluator.run_predictions()
            metrics = evaluator.compute_metrics()
            
            # Generate plots and save results
            evaluator.plot_results()
            evaluator.save_results()
            
            results[model_type] = {
                'metrics': metrics,
                'predictions': predictions,
                'actuals': actuals
            }
            
            print(f"✅ {model_type.upper()} evaluation completed successfully!")
            
        except Exception as e:
            print(f"❌ Error evaluating {model_type}: {e}")
            results[model_type] = {'error': str(e)}
    
    return results

def create_model_comparison_report(results, save_dir='evaluation_results'):
    """Create a comprehensive comparison report of all models."""
    print("📊 Creating model comparison report...")
    
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Prepare comparison data
    comparison_data = []
    
    for model_type, result in results.items():
        if 'error' in result:
            comparison_data.append({
                'Model': model_type.upper(),
                'Status': 'Error',
                'RMSE': 'N/A',
                'MAPE': 'N/A',
                'R²': 'N/A',
                'Directional_Accuracy': 'N/A',
                'Training_Epochs': 'N/A',
                'Val_Loss': 'N/A'
            })
        else:
            metrics = result['metrics']
            comparison_data.append({
                'Model': model_type.upper(),
                'Status': 'Success',
                'RMSE': f"{metrics['rmse']:.6f}",
                'MAPE': f"{metrics['mape']:.2f}%",
                'R²': f"{metrics['r2']:.4f}",
                'Directional_Accuracy': f"{metrics['directional_accuracy']:.2f}%",
                'Training_Epochs': metrics['training_epoch'],
                'Val_Loss': f"{metrics['val_loss']:.6f}"
            })
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(comparison_data)
    
    # Save comparison table
    comparison_path = os.path.join(save_dir, 'model_comparison_table.csv')
    comparison_df.to_csv(comparison_path, index=False)
    
    # Create comparison visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Hybrid Model Performance Comparison', fontsize=16)
    
    # Filter successful models for plotting
    successful_models = [r for r in results.values() if 'error' not in r]
    if successful_models:
        model_names = [r['metrics']['model_type'] for r in successful_models]
        rmse_values = [r['metrics']['rmse'] for r in successful_models]
        mape_values = [r['metrics']['mape'] for r in successful_models]
        r2_values = [r['metrics']['r2'] for r in successful_models]
        directional_acc = [r['metrics']['directional_accuracy'] for r in successful_models]
        
        # RMSE comparison
        axes[0, 0].bar(model_names, rmse_values, color='skyblue', alpha=0.8)
        axes[0, 0].set_title('RMSE Comparison (Lower is Better)')
        axes[0, 0].set_ylabel('RMSE')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # MAPE comparison
        axes[0, 1].bar(model_names, mape_values, color='lightcoral', alpha=0.8)
        axes[0, 1].set_title('MAPE Comparison (Lower is Better)')
        axes[0, 1].set_ylabel('MAPE (%)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # R² comparison
        axes[1, 0].bar(model_names, r2_values, color='lightgreen', alpha=0.8)
        axes[1, 0].set_title('R² Comparison (Higher is Better)')
        axes[1, 0].set_ylabel('R² Score')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Directional accuracy comparison
        axes[1, 1].bar(model_names, directional_acc, color='gold', alpha=0.8)
        axes[1, 1].set_title('Directional Accuracy Comparison (Higher is Better)')
        axes[1, 1].set_ylabel('Directional Accuracy (%)')
        axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # Save comparison plot
    comparison_plot_path = os.path.join(save_dir, 'model_comparison_visualization.png')
    plt.savefig(comparison_plot_path, dpi=300, bbox_inches='tight')
    
    plt.close()
    
    print(f"📊 Comparison report saved to: {save_dir}")
    print(f"   📋 Table: {comparison_path}")
    print(f"   📈 Visualization: {comparison_plot_path}")
    
    return comparison_df

def main():
    """Main function to demonstrate hybrid model evaluation."""
    print("🧪 HYBRID MODEL EVALUATION DEMONSTRATION")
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
        
        # Evaluate all models
        results = evaluate_all_models(
            processor,
            model_types=['lstm', 'cnn_lstm', 'lightweight_transformer']
        )
        
        # Create comparison report
        comparison_df = create_model_comparison_report(results)
        
        # Print summary
        print("\n" + "="*60)
        print("🏆 EVALUATION SUMMARY")
        print("="*60)
        
        for model_type, result in results.items():
            if 'error' in result:
                print(f"❌ {model_type.upper()}: {result['error']}")
            else:
                metrics = result['metrics']
                print(f"✅ {model_type.upper()}:")
                print(f"   RMSE: {metrics['rmse']:.6f}")
                print(f"   MAPE: {metrics['mape']:.2f}%")
                print(f"   R²: {metrics['r2']:.4f}")
                print(f"   Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
        
        print("\n🎉 Hybrid model evaluation pipeline completed!")
        
    except Exception as e:
        print(f"❌ Error during evaluation: {e}")

if __name__ == "__main__":
    main()
