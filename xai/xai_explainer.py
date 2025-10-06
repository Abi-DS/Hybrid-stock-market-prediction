"""
XAI Explainer for Hybrid Stock Forecasting Framework
Main module for generating explanations using SHAP and LIME
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
import json
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available. Install with: pip install shap")

try:
    import lime
    from lime import lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False
    print("Warning: LIME not available. Install with: pip install lime")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class XAIExplainer:
    """Main XAI explainer for hybrid stock forecasting models"""
    
    def __init__(self, output_dir: str = "xai/outputs"):
        self.output_dir = output_dir
        self.shap_available = SHAP_AVAILABLE
        self.lime_available = LIME_AVAILABLE
        
        # Create output directories
        os.makedirs(f"{output_dir}/shap_values", exist_ok=True)
        os.makedirs(f"{output_dir}/lime_explanations", exist_ok=True)
        os.makedirs(f"{output_dir}/feature_importance", exist_ok=True)
        os.makedirs(f"{output_dir}/figs", exist_ok=True)
        os.makedirs(f"{output_dir}/local_explanations", exist_ok=True)
        
        logger.info(f"XAI Explainer initialized. SHAP: {self.shap_available}, LIME: {self.lime_available}")
    
    def explain_model(self, model: Any, X: np.ndarray, feature_names: List[str], 
                     model_name: str, method: str = "both") -> Dict[str, Any]:
        """Generate explanations for a model using SHAP and/or LIME"""
        
        results = {
            'model_name': model_name,
            'timestamp': datetime.now().isoformat(),
            'method': method,
            'feature_names': feature_names,
            'shap_explanations': None,
            'lime_explanations': None,
            'feature_importance': None
        }
        
        try:
            # Generate SHAP explanations
            if method in ["shap", "both"] and self.shap_available:
                logger.info(f"Generating SHAP explanations for {model_name}")
                shap_results = self._generate_shap_explanations(model, X, feature_names, model_name)
                results['shap_explanations'] = shap_results
            
            # Generate LIME explanations
            if method in ["lime", "both"] and self.lime_available:
                logger.info(f"Generating LIME explanations for {model_name}")
                lime_results = self._generate_lime_explanations(model, X, feature_names, model_name)
                results['lime_explanations'] = lime_results
            
            # Generate feature importance
            logger.info(f"Generating feature importance for {model_name}")
            importance_results = self._generate_feature_importance(model, X, feature_names, model_name)
            results['feature_importance'] = importance_results
            
            # Save results
            self._save_explanations(results, model_name)
            
            logger.info(f"XAI explanations completed for {model_name}")
            return results
            
        except Exception as e:
            logger.error(f"Error generating explanations for {model_name}: {e}")
            return results
    
    def _generate_shap_explanations(self, model: Any, X: np.ndarray, 
                                   feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Generate SHAP explanations"""
        try:
            # Prepare model for SHAP
            def model_predict(X_input):
                if isinstance(X_input, np.ndarray):
                    X_tensor = torch.FloatTensor(X_input)
                else:
                    X_tensor = X_input
                
                model.eval()
                with torch.no_grad():
                    if len(X_tensor.shape) == 2:
                        # For tabular data
                        predictions = model(X_tensor)
                    else:
                        # For sequence data
                        predictions = model(X_tensor)
                    
                    if isinstance(predictions, tuple):
                        return predictions[0].numpy()
                    else:
                        return predictions.numpy()
            
            # Create SHAP explainer
            if len(X.shape) == 3:  # Sequence data
                # Use DeepExplainer for neural networks
                explainer = shap.DeepExplainer(model, X[:10])  # Use first 10 samples as background
                shap_values = explainer.shap_values(X)
            else:  # Tabular data
                # Use KernelExplainer for any model
                explainer = shap.KernelExplainer(model_predict, X[:10])
                shap_values = explainer.shap_values(X)
            
            # Calculate feature importance
            if isinstance(shap_values, list):
                shap_values = shap_values[0]  # Take first output
            
            # Get mean absolute SHAP values for feature importance
            feature_importance = np.mean(np.abs(shap_values), axis=0)
            
            # Create SHAP plots
            self._create_shap_plots(shap_values, X, feature_names, model_name)
            
            # Save SHAP values
            shap_file = f"{self.output_dir}/shap_values/shap_values_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.npz"
            np.savez(shap_file, shap_values=shap_values, feature_names=feature_names)
            
            return {
                'shap_values': shap_values.tolist(),
                'feature_importance': feature_importance.tolist(),
                'shap_file': shap_file,
                'summary_stats': {
                    'mean_abs_shap': np.mean(np.abs(shap_values)),
                    'max_abs_shap': np.max(np.abs(shap_values)),
                    'min_abs_shap': np.min(np.abs(shap_values))
                }
            }
            
        except Exception as e:
            logger.error(f"Error generating SHAP explanations: {e}")
            return {'error': str(e)}
    
    def _generate_lime_explanations(self, model: Any, X: np.ndarray, 
                                   feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Generate LIME explanations"""
        try:
            # Prepare model for LIME
            def model_predict(X_input):
                if isinstance(X_input, np.ndarray):
                    X_tensor = torch.FloatTensor(X_input)
                else:
                    X_tensor = X_input
                
                model.eval()
                with torch.no_grad():
                    predictions = model(X_tensor)
                    if isinstance(predictions, tuple):
                        return predictions[0].numpy()
                    else:
                        return predictions.numpy()
            
            # Create LIME explainer
            if len(X.shape) == 3:  # Sequence data
                # Flatten for LIME
                X_flat = X.reshape(X.shape[0], -1)
                explainer = lime_tabular.LimeTabularExplainer(
                    X_flat,
                    feature_names=feature_names * X.shape[1],  # Repeat feature names for each timestep
                    mode='regression',
                    discretize_continuous=True
                )
            else:  # Tabular data
                explainer = lime_tabular.LimeTabularExplainer(
                    X,
                    feature_names=feature_names,
                    mode='regression',
                    discretize_continuous=True
                )
            
            # Generate explanations for a few samples
            explanations = []
            num_samples = min(5, len(X))  # Explain first 5 samples
            
            for i in range(num_samples):
                if len(X.shape) == 3:
                    sample = X[i].flatten()
                else:
                    sample = X[i]
                
                explanation = explainer.explain_instance(
                    sample,
                    model_predict,
                    num_features=min(10, len(feature_names))
                )
                
                explanations.append({
                    'sample_idx': i,
                    'explanation': explanation.as_list(),
                    'score': explanation.score
                })
            
            # Save LIME explanations
            lime_file = f"{self.output_dir}/lime_explanations/lime_explanations_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(lime_file, 'w') as f:
                json.dump(explanations, f, indent=2)
            
            return {
                'explanations': explanations,
                'lime_file': lime_file,
                'num_samples': num_samples
            }
            
        except Exception as e:
            logger.error(f"Error generating LIME explanations: {e}")
            return {'error': str(e)}
    
    def _generate_feature_importance(self, model: Any, X: np.ndarray, 
                                    feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Generate feature importance using permutation importance"""
        try:
            # Get baseline prediction
            model.eval()
            with torch.no_grad():
                X_tensor = torch.FloatTensor(X)
                baseline_pred = model(X_tensor)
                if isinstance(baseline_pred, tuple):
                    baseline_pred = baseline_pred[0]
                baseline_score = baseline_pred.mean().item()
            
            # Calculate permutation importance
            importance_scores = []
            
            for i in range(len(feature_names)):
                # Create permuted data
                X_permuted = X.copy()
                if len(X.shape) == 3:  # Sequence data
                    X_permuted[:, :, i] = np.random.permutation(X_permuted[:, :, i])
                else:  # Tabular data
                    X_permuted[:, i] = np.random.permutation(X_permuted[:, i])
                
                # Get prediction with permuted feature
                with torch.no_grad():
                    X_perm_tensor = torch.FloatTensor(X_permuted)
                    perm_pred = model(X_perm_tensor)
                    if isinstance(perm_pred, tuple):
                        perm_pred = perm_pred[0]
                    perm_score = perm_pred.mean().item()
                
                # Importance = baseline - permuted
                importance = baseline_score - perm_score
                importance_scores.append(importance)
            
            # Normalize importance scores
            importance_scores = np.array(importance_scores)
            importance_scores = np.abs(importance_scores)  # Take absolute values
            importance_scores = importance_scores / np.sum(importance_scores)  # Normalize
            
            # Create feature importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importance_scores,
                'rank': range(1, len(feature_names) + 1)
            }).sort_values('importance', ascending=False)
            
            # Save feature importance
            importance_file = f"{self.output_dir}/feature_importance/feature_importance_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            importance_df.to_csv(importance_file, index=False)
            
            # Create feature importance plot
            self._create_feature_importance_plot(importance_df, model_name)
            
            return {
                'importance_scores': importance_scores.tolist(),
                'importance_df': importance_df.to_dict('records'),
                'importance_file': importance_file,
                'top_features': importance_df.head(10).to_dict('records')
            }
            
        except Exception as e:
            logger.error(f"Error generating feature importance: {e}")
            return {'error': str(e)}
    
    def _create_shap_plots(self, shap_values: np.ndarray, X: np.ndarray, 
                          feature_names: List[str], model_name: str):
        """Create SHAP visualization plots"""
        try:
            plt.style.use('seaborn-v0_8')
            
            # Summary plot
            fig, ax = plt.subplots(figsize=(10, 8))
            shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
            plt.title(f'SHAP Summary Plot - {model_name}')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/shap_summary_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
            # Bar plot
            fig, ax = plt.subplots(figsize=(10, 6))
            shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar", show=False)
            plt.title(f'SHAP Feature Importance - {model_name}')
            plt.tight_layout()
            plt.savefig(f"{self.output_dir}/figs/shap_bar_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating SHAP plots: {e}")
    
    def _create_feature_importance_plot(self, importance_df: pd.DataFrame, model_name: str):
        """Create feature importance visualization"""
        try:
            plt.figure(figsize=(12, 8))
            
            # Top 15 features
            top_features = importance_df.head(15)
            
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title(f'Feature Importance - {model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            
            plt.savefig(f"{self.output_dir}/figs/feature_importance_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png", 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        except Exception as e:
            logger.error(f"Error creating feature importance plot: {e}")
    
    def _save_explanations(self, results: Dict[str, Any], model_name: str):
        """Save explanation results to JSON"""
        try:
            # Remove non-serializable items
            save_results = results.copy()
            if 'shap_explanations' in save_results and save_results['shap_explanations']:
                if 'shap_values' in save_results['shap_explanations']:
                    del save_results['shap_explanations']['shap_values']
            
            # Save to JSON
            results_file = f"{self.output_dir}/xai_results_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(results_file, 'w') as f:
                json.dump(save_results, f, indent=2)
            
            logger.info(f"XAI results saved to {results_file}")
            
        except Exception as e:
            logger.error(f"Error saving explanations: {e}")
    
    def compare_models_explanations(self, model_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compare explanations across multiple models"""
        try:
            comparison = {
                'timestamp': datetime.now().isoformat(),
                'models_compared': list(model_results.keys()),
                'comparison_metrics': {},
                'top_features_by_model': {},
                'consensus_features': []
            }
            
            # Extract top features from each model
            all_features = set()
            model_top_features = {}
            
            for model_name, results in model_results.items():
                if 'feature_importance' in results and results['feature_importance']:
                    importance_df = pd.DataFrame(results['feature_importance']['importance_df'])
                    top_features = importance_df.head(10)['feature'].tolist()
                    model_top_features[model_name] = top_features
                    all_features.update(top_features)
            
            # Find consensus features
            feature_counts = {}
            for features in model_top_features.values():
                for feature in features:
                    feature_counts[feature] = feature_counts.get(feature, 0) + 1
            
            # Features that appear in multiple models
            consensus_features = [f for f, count in feature_counts.items() if count > 1]
            comparison['consensus_features'] = sorted(consensus_features, 
                                                   key=lambda x: feature_counts[x], reverse=True)
            
            comparison['top_features_by_model'] = model_top_features
            comparison['comparison_metrics'] = {
                'total_unique_features': len(all_features),
                'consensus_features_count': len(consensus_features),
                'consensus_ratio': len(consensus_features) / len(all_features) if all_features else 0
            }
            
            # Save comparison
            comparison_file = f"{self.output_dir}/model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(comparison_file, 'w') as f:
                json.dump(comparison, f, indent=2)
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing model explanations: {e}")
            return {'error': str(e)}

def main():
    """Test the XAI explainer"""
    print("🧪 Testing XAI Explainer...")
    
    # Create sample data
    np.random.seed(42)
    X = np.random.randn(100, 30, 10)  # 100 samples, 30 timesteps, 10 features
    feature_names = [f'feature_{i}' for i in range(10)]
    
    # Create a simple model for testing
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(10, 32, batch_first=True)
            self.fc = nn.Linear(32, 1)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    model = SimpleModel()
    
    # Test XAI explainer
    explainer = XAIExplainer()
    results = explainer.explain_model(model, X, feature_names, "test_model", method="both")
    
    print("✅ XAI Explainer test completed!")
    print(f"Results keys: {list(results.keys())}")

if __name__ == "__main__":
    main()




