"""
SHAP Utilities for XAI Module
Specialized utilities for SHAP-based explanations
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

logger = logging.getLogger(__name__)

class SHAPExplainer:
    """Specialized SHAP explainer for stock forecasting models"""
    
    def __init__(self, output_dir: str = "xai/outputs"):
        self.output_dir = output_dir
        self.shap_available = SHAP_AVAILABLE
        
        if not self.shap_available:
            logger.warning("SHAP not available. Install with: pip install shap")
    
    def explain_lstm_model(self, model: nn.Module, X: np.ndarray, 
                          feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Generate SHAP explanations for LSTM models"""
        if not self.shap_available:
            return {'error': 'SHAP not available'}
        
        try:
            # Prepare model wrapper for SHAP
            def model_predict(X_input):
                model.eval()
                with torch.no_grad():
                    if isinstance(X_input, np.ndarray):
                        X_tensor = torch.FloatTensor(X_input)
                    else:
                        X_tensor = X_input
                    
                    predictions = model(X_tensor)
                    if isinstance(predictions, tuple):
                        return predictions[0].numpy()
                    else:
                        return predictions.numpy()
            
            # Use DeepExplainer for LSTM
            background = X[:10]  # Use first 10 samples as background
            explainer = shap.DeepExplainer(model, background)
            shap_values = explainer.shap_values(X)
            
            # Handle multiple outputs
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # Calculate feature importance
            feature_importance = self._calculate_feature_importance(shap_values, feature_names)
            
            # Generate visualizations
            self._create_lstm_shap_plots(shap_values, X, feature_names, model_name)
            
            return {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'model_type': 'LSTM',
                'explanation_method': 'DeepExplainer'
            }
            
        except Exception as e:
            logger.error(f"Error explaining LSTM model: {e}")
            return {'error': str(e)}
    
    def explain_transformer_model(self, model: nn.Module, X: np.ndarray, 
                                 feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Generate SHAP explanations for Transformer models"""
        if not self.shap_available:
            return {'error': 'SHAP not available'}
        
        try:
            # Prepare model wrapper for SHAP
            def model_predict(X_input):
                model.eval()
                with torch.no_grad():
                    if isinstance(X_input, np.ndarray):
                        X_tensor = torch.FloatTensor(X_input)
                    else:
                        X_tensor = X_input
                    
                    predictions = model(X_tensor)
                    if isinstance(predictions, tuple):
                        return predictions[0].numpy()
                    else:
                        return predictions.numpy()
            
            # Use DeepExplainer for Transformer
            background = X[:10]
            explainer = shap.DeepExplainer(model, background)
            shap_values = explainer.shap_values(X)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # Calculate attention-based feature importance
            feature_importance = self._calculate_transformer_importance(shap_values, X, feature_names)
            
            # Generate visualizations
            self._create_transformer_shap_plots(shap_values, X, feature_names, model_name)
            
            return {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'model_type': 'Transformer',
                'explanation_method': 'DeepExplainer'
            }
            
        except Exception as e:
            logger.error(f"Error explaining Transformer model: {e}")
            return {'error': str(e)}
    
    def explain_cnn_lstm_model(self, model: nn.Module, X: np.ndarray, 
                              feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Generate SHAP explanations for CNN+LSTM models"""
        if not self.shap_available:
            return {'error': 'SHAP not available'}
        
        try:
            # Prepare model wrapper for SHAP
            def model_predict(X_input):
                model.eval()
                with torch.no_grad():
                    if isinstance(X_input, np.ndarray):
                        X_tensor = torch.FloatTensor(X_input)
                    else:
                        X_tensor = X_input
                    
                    predictions = model(X_tensor)
                    if isinstance(predictions, tuple):
                        return predictions[0].numpy()
                    else:
                        return predictions.numpy()
            
            # Use DeepExplainer for CNN+LSTM
            background = X[:10]
            explainer = shap.DeepExplainer(model, background)
            shap_values = explainer.shap_values(X)
            
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            
            # Calculate CNN+LSTM specific importance
            feature_importance = self._calculate_cnn_lstm_importance(shap_values, X, feature_names)
            
            # Generate visualizations
            self._create_cnn_lstm_shap_plots(shap_values, X, feature_names, model_name)
            
            return {
                'shap_values': shap_values,
                'feature_importance': feature_importance,
                'model_type': 'CNN+LSTM',
                'explanation_method': 'DeepExplainer'
            }
            
        except Exception as e:
            logger.error(f"Error explaining CNN+LSTM model: {e}")
            return {'error': str(e)}
    
    def _calculate_feature_importance(self, shap_values: np.ndarray, 
                                    feature_names: List[str]) -> Dict[str, float]:
        """Calculate feature importance from SHAP values"""
        try:
            # Calculate mean absolute SHAP values
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            
            # For sequence data, average across time steps
            if len(mean_abs_shap.shape) > 1:
                mean_abs_shap = np.mean(mean_abs_shap, axis=0)
            
            # Normalize to sum to 1
            normalized_importance = mean_abs_shap / np.sum(mean_abs_shap)
            
            # Create feature importance dictionary
            importance_dict = {}
            for i, feature in enumerate(feature_names):
                if i < len(normalized_importance):
                    importance_dict[feature] = float(normalized_importance[i])
            
            return importance_dict
            
        except Exception as e:
            logger.error(f"Error calculating feature importance: {e}")
            return {}
    
    def _calculate_transformer_importance(self, shap_values: np.ndarray, X: np.ndarray, 
                                        feature_names: List[str]) -> Dict[str, float]:
        """Calculate importance for Transformer models with attention consideration"""
        try:
            # Calculate mean absolute SHAP values
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            
            # For sequence data, average across time steps
            if len(mean_abs_shap.shape) > 1:
                mean_abs_shap = np.mean(mean_abs_shap, axis=0)
            
            # Apply attention weighting (simplified)
            attention_weights = np.ones_like(mean_abs_shap)
            if len(X.shape) == 3:  # Sequence data
                # Give more weight to recent timesteps
                time_weights = np.linspace(0.5, 1.0, X.shape[1])
                attention_weights = np.tile(time_weights, (len(feature_names), 1)).T.flatten()
            
            weighted_importance = mean_abs_shap * attention_weights
            normalized_importance = weighted_importance / np.sum(weighted_importance)
            
            importance_dict = {}
            for i, feature in enumerate(feature_names):
                if i < len(normalized_importance):
                    importance_dict[feature] = float(normalized_importance[i])
            
            return importance_dict
            
        except Exception as e:
            logger.error(f"Error calculating Transformer importance: {e}")
            return {}
    
    def _calculate_cnn_lstm_importance(self, shap_values: np.ndarray, X: np.ndarray, 
                                     feature_names: List[str]) -> Dict[str, float]:
        """Calculate importance for CNN+LSTM models"""
        try:
            # Calculate mean absolute SHAP values
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
            
            # For sequence data, average across time steps
            if len(mean_abs_shap.shape) > 1:
                mean_abs_shap = np.mean(mean_abs_shap, axis=0)
            
            # Apply CNN+LSTM specific weighting
            # Give more weight to features that are important for both CNN and LSTM
            cnn_weights = np.ones_like(mean_abs_shap)
            lstm_weights = np.ones_like(mean_abs_shap)
            
            # CNN typically focuses on local patterns
            if len(X.shape) == 3:  # Sequence data
                # Give more weight to features that vary significantly
                feature_variance = np.var(X, axis=(0, 1))
                cnn_weights = feature_variance / np.max(feature_variance)
            
            # LSTM focuses on temporal patterns
            if len(X.shape) == 3:  # Sequence data
                # Give more weight to features with strong temporal correlation
                temporal_corr = np.corrcoef(X.reshape(-1, X.shape[-1]).T)[0]
                lstm_weights = np.abs(temporal_corr)
            
            # Combine CNN and LSTM weights
            combined_weights = (cnn_weights + lstm_weights) / 2
            weighted_importance = mean_abs_shap * combined_weights
            normalized_importance = weighted_importance / np.sum(weighted_importance)
            
            importance_dict = {}
            for i, feature in enumerate(feature_names):
                if i < len(normalized_importance):
                    importance_dict[feature] = float(normalized_importance[i])
            
            return importance_dict
            
        except Exception as e:
            logger.error(f"Error calculating CNN+LSTM importance: {e}")
            return {}
    
    def _create_lstm_shap_plots(self, shap_values: np.ndarray, X: np.ndarray, 
                               feature_names: List[str], model_name: str):
        """Create SHAP plots for LSTM models"""
        try:
            plt.style.use('seaborn-v0_8')
            
            # Summary plot
            fig, ax = plt.subplots(figsize=(12, 8))
            shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
            plt.title(f'SHAP Summary - LSTM {model_name}')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/lstm_shap_summary_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Waterfall plot for first sample
            if len(shap_values) > 0:
                fig, ax = plt.subplots(figsize=(10, 6))
                shap.waterfall_plot(shap_values[0], show=False)
                plt.title(f'SHAP Waterfall - LSTM {model_name} (Sample 1)')
                plt.tight_layout()
                plt.savefig(f"{self.output_dir}/figs/lstm_shap_waterfall_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
        except Exception as e:
            logger.error(f"Error creating LSTM SHAP plots: {e}")
    
    def _create_transformer_shap_plots(self, shap_values: np.ndarray, X: np.ndarray, 
                                     feature_names: List[str], model_name: str):
        """Create SHAP plots for Transformer models"""
        try:
            plt.style.use('seaborn-v0_8')
            
            # Summary plot
            fig, ax = plt.subplots(figsize=(12, 8))
            shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
            plt.title(f'SHAP Summary - Transformer {model_name}')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/transformer_shap_summary_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Bar plot
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar", show=False)
            plt.title(f'SHAP Feature Importance - Transformer {model_name}')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/transformer_shap_bar_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating Transformer SHAP plots: {e}")
    
    def _create_cnn_lstm_shap_plots(self, shap_values: np.ndarray, X: np.ndarray, 
                                   feature_names: List[str], model_name: str):
        """Create SHAP plots for CNN+LSTM models"""
        try:
            plt.style.use('seaborn-v0_8')
            
            # Summary plot
            fig, ax = plt.subplots(figsize=(12, 8))
            shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
            plt.title(f'SHAP Summary - CNN+LSTM {model_name}')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/cnn_lstm_shap_summary_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Heatmap for sequence data
            if len(X.shape) == 3:
                fig, ax = plt.subplots(figsize=(12, 8))
                shap_values_2d = shap_values.reshape(shap_values.shape[0], -1)
                X_2d = X.reshape(X.shape[0], -1)
                shap.summary_plot(shap_values_2d, X_2d, show=False)
                plt.title(f'SHAP Heatmap - CNN+LSTM {model_name}')
                plt.tight_layout()
                plt.savefig(f"{self.output_dir}/figs/cnn_lstm_shap_heatmap_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                           dpi=300, bbox_inches='tight')
                plt.close()
            
        except Exception as e:
            logger.error(f"Error creating CNN+LSTM SHAP plots: {e}")
    
    def generate_shap_report(self, model_results: Dict[str, Dict[str, Any]], 
                           output_file: str = None) -> str:
        """Generate comprehensive SHAP report"""
        try:
            if output_file is None:
                output_file = f"{self.output_dir}/shap_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            
            # Create HTML report
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>SHAP Analysis Report</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                    .model-section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                    .feature-list {{ background-color: #f9f9f9; padding: 10px; border-radius: 3px; }}
                    .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e7f3ff; border-radius: 3px; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>SHAP Analysis Report</h1>
                    <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
            """
            
            for model_name, results in model_results.items():
                if 'error' not in results:
                    html_content += f"""
                    <div class="model-section">
                        <h2>{model_name}</h2>
                        <p><strong>Model Type:</strong> {results.get('model_type', 'Unknown')}</p>
                        <p><strong>Explanation Method:</strong> {results.get('explanation_method', 'Unknown')}</p>
                        
                        <h3>Top Features by Importance:</h3>
                        <div class="feature-list">
                    """
                    
                    if 'feature_importance' in results:
                        sorted_features = sorted(results['feature_importance'].items(), 
                                               key=lambda x: x[1], reverse=True)
                        for feature, importance in sorted_features[:10]:
                            html_content += f"<p><strong>{feature}:</strong> {importance:.4f}</p>"
                    
                    html_content += """
                        </div>
                    </div>
                    """
            
            html_content += """
            </body>
            </html>
            """
            
            # Save HTML report
            with open(output_file, 'w') as f:
                f.write(html_content)
            
            logger.info(f"SHAP report saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Error generating SHAP report: {e}")
            return ""

def main():
    """Test SHAP utilities"""
    print("🧪 Testing SHAP Utilities...")
    
    if not SHAP_AVAILABLE:
        print("❌ SHAP not available. Install with: pip install shap")
        return
    
    # Create sample data
    np.random.seed(42)
    X = np.random.randn(50, 30, 10)
    feature_names = [f'feature_{i}' for i in range(10)]
    
    # Create simple model
    class SimpleLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(10, 32, batch_first=True)
            self.fc = nn.Linear(32, 1)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    model = SimpleLSTM()
    
    # Test SHAP explainer
    explainer = SHAPExplainer()
    results = explainer.explain_lstm_model(model, X, feature_names, "test_lstm")
    
    print("✅ SHAP Utilities test completed!")
    print(f"Results keys: {list(results.keys())}")

if __name__ == "__main__":
    main()




