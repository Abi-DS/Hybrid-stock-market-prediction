"""
LIME Utilities for XAI Module
Specialized utilities for LIME-based local explanations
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
    import lime
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False

logger = logging.getLogger(__name__)

class LIMEExplainer:
    """Specialized LIME explainer for stock forecasting models"""
    
    def __init__(self, output_dir: str = "xai/outputs"):
        self.output_dir = output_dir
        self.lime_available = LIME_AVAILABLE
        
        if not self.lime_available:
            logger.warning("LIME not available. Install with: pip install lime")
    
    def explain_lstm_model(self, model: nn.Module, X: np.ndarray, 
                          feature_names: List[str], model_name: str, 
                          num_samples: int = 5) -> Dict[str, Any]:
        """Generate LIME explanations for LSTM models"""
        if not self.lime_available:
            return {'error': 'LIME not available'}
        
        try:
            # Prepare model wrapper for LIME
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
            
            # Flatten sequence data for LIME
            if len(X.shape) == 3:  # Sequence data
                X_flat = X.reshape(X.shape[0], -1)
                # Create extended feature names for flattened data
                extended_feature_names = []
                for t in range(X.shape[1]):
                    for f in feature_names:
                        extended_feature_names.append(f"{f}_t{t}")
            else:
                X_flat = X
                extended_feature_names = feature_names
            
            # Create LIME explainer
            explainer = lime_tabular.LimeTabularExplainer(
                X_flat,
                feature_names=extended_feature_names,
                mode='regression',
                discretize_continuous=True,
                random_state=42
            )
            
            # Generate explanations for selected samples
            explanations = []
            sample_indices = np.random.choice(len(X_flat), min(num_samples, len(X_flat)), replace=False)
            
            for i, sample_idx in enumerate(sample_indices):
                sample = X_flat[sample_idx]
                
                # Generate explanation
                explanation = explainer.explain_instance(
                    sample,
                    model_predict,
                    num_features=min(15, len(extended_feature_names)),
                    num_samples=1000
                )
                
                # Extract explanation data
                exp_data = {
                    'sample_idx': int(sample_idx),
                    'prediction': float(explanation.predicted_value),
                    'explanation_score': float(explanation.score),
                    'feature_weights': explanation.as_list(),
                    'feature_importance': dict(explanation.as_list())
                }
                
                explanations.append(exp_data)
            
            # Generate visualizations
            self._create_lime_plots(explanations, model_name, extended_feature_names)
            
            return {
                'explanations': explanations,
                'model_type': 'LSTM',
                'explanation_method': 'LimeTabularExplainer',
                'num_samples': len(explanations),
                'feature_names': extended_feature_names
            }
            
        except Exception as e:
            logger.error(f"Error explaining LSTM model with LIME: {e}")
            return {'error': str(e)}
    
    def explain_transformer_model(self, model: nn.Module, X: np.ndarray, 
                                 feature_names: List[str], model_name: str, 
                                 num_samples: int = 5) -> Dict[str, Any]:
        """Generate LIME explanations for Transformer models"""
        if not self.lime_available:
            return {'error': 'LIME not available'}
        
        try:
            # Prepare model wrapper for LIME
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
            
            # Flatten sequence data for LIME
            if len(X.shape) == 3:  # Sequence data
                X_flat = X.reshape(X.shape[0], -1)
                # Create extended feature names for flattened data
                extended_feature_names = []
                for t in range(X.shape[1]):
                    for f in feature_names:
                        extended_feature_names.append(f"{f}_t{t}")
            else:
                X_flat = X
                extended_feature_names = feature_names
            
            # Create LIME explainer with Transformer-specific settings
            explainer = lime_tabular.LimeTabularExplainer(
                X_flat,
                feature_names=extended_feature_names,
                mode='regression',
                discretize_continuous=True,
                random_state=42,
                kernel_width=0.75  # Slightly wider kernel for Transformer
            )
            
            # Generate explanations for selected samples
            explanations = []
            sample_indices = np.random.choice(len(X_flat), min(num_samples, len(X_flat)), replace=False)
            
            for i, sample_idx in enumerate(sample_indices):
                sample = X_flat[sample_idx]
                
                # Generate explanation
                explanation = explainer.explain_instance(
                    sample,
                    model_predict,
                    num_features=min(20, len(extended_feature_names)),
                    num_samples=1500  # More samples for Transformer
                )
                
                # Extract explanation data
                exp_data = {
                    'sample_idx': int(sample_idx),
                    'prediction': float(explanation.predicted_value),
                    'explanation_score': float(explanation.score),
                    'feature_weights': explanation.as_list(),
                    'feature_importance': dict(explanation.as_list())
                }
                
                explanations.append(exp_data)
            
            # Generate visualizations
            self._create_lime_plots(explanations, model_name, extended_feature_names)
            
            return {
                'explanations': explanations,
                'model_type': 'Transformer',
                'explanation_method': 'LimeTabularExplainer',
                'num_samples': len(explanations),
                'feature_names': extended_feature_names
            }
            
        except Exception as e:
            logger.error(f"Error explaining Transformer model with LIME: {e}")
            return {'error': str(e)}
    
    def explain_cnn_lstm_model(self, model: nn.Module, X: np.ndarray, 
                              feature_names: List[str], model_name: str, 
                              num_samples: int = 5) -> Dict[str, Any]:
        """Generate LIME explanations for CNN+LSTM models"""
        if not self.lime_available:
            return {'error': 'LIME not available'}
        
        try:
            # Prepare model wrapper for LIME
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
            
            # Flatten sequence data for LIME
            if len(X.shape) == 3:  # Sequence data
                X_flat = X.reshape(X.shape[0], -1)
                # Create extended feature names for flattened data
                extended_feature_names = []
                for t in range(X.shape[1]):
                    for f in feature_names:
                        extended_feature_names.append(f"{f}_t{t}")
            else:
                X_flat = X
                extended_feature_names = feature_names
            
            # Create LIME explainer with CNN+LSTM specific settings
            explainer = lime_tabular.LimeTabularExplainer(
                X_flat,
                feature_names=extended_feature_names,
                mode='regression',
                discretize_continuous=True,
                random_state=42,
                kernel_width=0.5  # Narrower kernel for CNN+LSTM
            )
            
            # Generate explanations for selected samples
            explanations = []
            sample_indices = np.random.choice(len(X_flat), min(num_samples, len(X_flat)), replace=False)
            
            for i, sample_idx in enumerate(sample_indices):
                sample = X_flat[sample_idx]
                
                # Generate explanation
                explanation = explainer.explain_instance(
                    sample,
                    model_predict,
                    num_features=min(18, len(extended_feature_names)),
                    num_samples=1200
                )
                
                # Extract explanation data
                exp_data = {
                    'sample_idx': int(sample_idx),
                    'prediction': float(explanation.predicted_value),
                    'explanation_score': float(explanation.score),
                    'feature_weights': explanation.as_list(),
                    'feature_importance': dict(explanation.as_list())
                }
                
                explanations.append(exp_data)
            
            # Generate visualizations
            self._create_lime_plots(explanations, model_name, extended_feature_names)
            
            return {
                'explanations': explanations,
                'model_type': 'CNN+LSTM',
                'explanation_method': 'LimeTabularExplainer',
                'num_samples': len(explanations),
                'feature_names': extended_feature_names
            }
            
        except Exception as e:
            logger.error(f"Error explaining CNN+LSTM model with LIME: {e}")
            return {'error': str(e)}
    
    def _create_lime_plots(self, explanations: List[Dict], model_name: str, 
                          feature_names: List[str]):
        """Create LIME visualization plots"""
        try:
            plt.style.use('seaborn-v0_8')
            
            # Feature importance across samples
            self._plot_feature_importance_heatmap(explanations, model_name)
            
            # Prediction vs explanation score
            self._plot_prediction_vs_score(explanations, model_name)
            
            # Top features across all samples
            self._plot_top_features(explanations, model_name)
            
        except Exception as e:
            logger.error(f"Error creating LIME plots: {e}")
    
    def _plot_feature_importance_heatmap(self, explanations: List[Dict], model_name: str):
        """Create heatmap of feature importance across samples"""
        try:
            # Extract feature importance for each sample
            all_features = set()
            for exp in explanations:
                all_features.update(exp['feature_importance'].keys())
            
            all_features = sorted(list(all_features))
            
            # Create matrix
            importance_matrix = np.zeros((len(explanations), len(all_features)))
            
            for i, exp in enumerate(explanations):
                for j, feature in enumerate(all_features):
                    if feature in exp['feature_importance']:
                        importance_matrix[i, j] = exp['feature_importance'][feature]
            
            # Create heatmap
            plt.figure(figsize=(15, 8))
            sns.heatmap(importance_matrix, 
                       xticklabels=all_features,
                       yticklabels=[f'Sample {i+1}' for i in range(len(explanations))],
                       cmap='RdYlBu_r', center=0, annot=True, fmt='.3f')
            plt.title(f'LIME Feature Importance Heatmap - {model_name}')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/lime_heatmap_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating LIME heatmap: {e}")
    
    def _plot_prediction_vs_score(self, explanations: List[Dict], model_name: str):
        """Plot prediction values vs explanation scores"""
        try:
            predictions = [exp['prediction'] for exp in explanations]
            scores = [exp['explanation_score'] for exp in explanations]
            
            plt.figure(figsize=(10, 6))
            plt.scatter(predictions, scores, alpha=0.7, s=100)
            plt.xlabel('Predicted Value')
            plt.ylabel('Explanation Score')
            plt.title(f'Prediction vs Explanation Score - {model_name}')
            plt.grid(True, alpha=0.3)
            
            # Add trend line
            z = np.polyfit(predictions, scores, 1)
            p = np.poly1d(z)
            plt.plot(predictions, p(predictions), "r--", alpha=0.8)
            
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/lime_prediction_score_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating prediction vs score plot: {e}")
    
    def _plot_top_features(self, explanations: List[Dict], model_name: str):
        """Plot top features across all samples"""
        try:
            # Aggregate feature importance across all samples
            feature_importance = {}
            for exp in explanations:
                for feature, importance in exp['feature_importance'].items():
                    if feature not in feature_importance:
                        feature_importance[feature] = []
                    feature_importance[feature].append(abs(importance))
            
            # Calculate mean importance for each feature
            mean_importance = {f: np.mean(imp) for f, imp in feature_importance.items()}
            
            # Get top 15 features
            top_features = sorted(mean_importance.items(), key=lambda x: x[1], reverse=True)[:15]
            
            features, importances = zip(*top_features)
            
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(features)), importances)
            plt.yticks(range(len(features)), features)
            plt.xlabel('Mean Absolute Importance')
            plt.title(f'Top Features by LIME Importance - {model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/lime_top_features_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating top features plot: {e}")
    
    def generate_lime_report(self, model_results: Dict[str, Dict[str, Any]], 
                           output_file: str = None) -> str:
        """Generate comprehensive LIME report"""
        try:
            if output_file is None:
                output_file = f"{self.output_dir}/lime_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            
            # Create HTML report
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>LIME Analysis Report</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; }}
                    .model-section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                    .sample-section {{ margin: 10px 0; padding: 10px; background-color: #f9f9f9; border-radius: 3px; }}
                    .feature-list {{ background-color: #e7f3ff; padding: 10px; border-radius: 3px; margin: 5px 0; }}
                    .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e7f3ff; border-radius: 3px; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>LIME Analysis Report</h1>
                    <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
                </div>
            """
            
            for model_name, results in model_results.items():
                if 'error' not in results and 'explanations' in results:
                    html_content += f"""
                    <div class="model-section">
                        <h2>{model_name}</h2>
                        <p><strong>Model Type:</strong> {results.get('model_type', 'Unknown')}</p>
                        <p><strong>Explanation Method:</strong> {results.get('explanation_method', 'Unknown')}</p>
                        <p><strong>Number of Samples:</strong> {results.get('num_samples', 0)}</p>
                        
                        <h3>Sample Explanations:</h3>
                    """
                    
                    for i, exp in enumerate(results['explanations'][:3]):  # Show first 3 samples
                        html_content += f"""
                        <div class="sample-section">
                            <h4>Sample {exp['sample_idx'] + 1}</h4>
                            <div class="metric">Prediction: {exp['prediction']:.4f}</div>
                            <div class="metric">Explanation Score: {exp['explanation_score']:.4f}</div>
                            
                            <h5>Top Features:</h5>
                            <div class="feature-list">
                        """
                        
                        # Show top 10 features for this sample
                        sorted_features = sorted(exp['feature_importance'].items(), 
                                               key=lambda x: abs(x[1]), reverse=True)[:10]
                        for feature, importance in sorted_features:
                            html_content += f"<p><strong>{feature}:</strong> {importance:.4f}</p>"
                        
                        html_content += """
                            </div>
                        </div>
                        """
                    
                    html_content += """
                    </div>
                    """
            
            html_content += """
            </body>
            </html>
            """
            
            # Save HTML report
            with open(output_file, 'w') as f:
                f.write(html_content)
            
            logger.info(f"LIME report saved to {output_file}")
            return output_file
            
        except Exception as e:
            logger.error(f"Error generating LIME report: {e}")
            return ""

def main():
    """Test LIME utilities"""
    print("🧪 Testing LIME Utilities...")
    
    if not LIME_AVAILABLE:
        print("❌ LIME not available. Install with: pip install lime")
        return
    
    # Create sample data
    np.random.seed(42)
    X = np.random.randn(20, 30, 5)  # Smaller dataset for testing
    feature_names = [f'feature_{i}' for i in range(5)]
    
    # Create simple model
    class SimpleLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(5, 16, batch_first=True)
            self.fc = nn.Linear(16, 1)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    model = SimpleLSTM()
    
    # Test LIME explainer
    explainer = LIMEExplainer()
    results = explainer.explain_lstm_model(model, X, feature_names, "test_lstm", num_samples=3)
    
    print("✅ LIME Utilities test completed!")
    print(f"Results keys: {list(results.keys())}")

if __name__ == "__main__":
    main()




