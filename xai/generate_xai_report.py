"""
XAI Report Generation System
Generates comprehensive explainability reports for the hybrid stock forecasting framework
"""

import os
import sys
import numpy as np
import pandas as pd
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

from xai_explainer import XAIExplainer
from shap_utils import SHAPExplainer
from lime_utils import LIMEExplainer
from feature_grouping import FeatureGrouper

logger = logging.getLogger(__name__)

class XAIReportGenerator:
    """Generates comprehensive XAI reports for multiple models"""
    
    def __init__(self, output_dir: str = "xai/outputs"):
        self.output_dir = output_dir
        self.xai_explainer = XAIExplainer(output_dir)
        self.shap_explainer = SHAPExplainer(output_dir)
        self.lime_explainer = LIMEExplainer(output_dir)
        self.feature_grouper = FeatureGrouper(output_dir)
        
        # Create output directories
        os.makedirs(f"{output_dir}/reports", exist_ok=True)
        os.makedirs(f"{output_dir}/figs", exist_ok=True)
        os.makedirs(f"{output_dir}/data", exist_ok=True)
    
    def generate_comprehensive_report(self, models: Dict[str, Any], 
                                    X: np.ndarray, feature_names: List[str],
                                    model_names: List[str] = None) -> Dict[str, Any]:
        """Generate comprehensive XAI report for multiple models"""
        try:
            if model_names is None:
                model_names = list(models.keys())
            
            logger.info(f"Generating comprehensive XAI report for {len(model_names)} models")
            
            # Initialize results
            report_results = {
                'timestamp': datetime.now().isoformat(),
                'models_analyzed': model_names,
                'feature_names': feature_names,
                'data_shape': X.shape,
                'model_results': {},
                'comparison_analysis': {},
                'consensus_features': [],
                'report_files': []
            }
            
            # Analyze each model
            for model_name in model_names:
                if model_name in models:
                    logger.info(f"Analyzing model: {model_name}")
                    
                    # Get model
                    model = models[model_name]
                    
                    # Generate XAI explanations
                    model_results = self._analyze_single_model(
                        model, X, feature_names, model_name
                    )
                    
                    report_results['model_results'][model_name] = model_results
            
            # Generate comparison analysis
            report_results['comparison_analysis'] = self._generate_comparison_analysis(
                report_results['model_results']
            )
            
            # Generate consensus features
            report_results['consensus_features'] = self._find_consensus_features(
                report_results['model_results']
            )
            
            # Create visualizations
            viz_files = self._create_comprehensive_visualizations(report_results)
            report_results['report_files'].extend(viz_files)
            
            # Generate HTML report
            html_report = self._generate_html_report(report_results)
            report_results['report_files'].append(html_report)
            
            # Save JSON report
            json_report = self._save_json_report(report_results)
            report_results['report_files'].append(json_report)
            
            logger.info(f"Comprehensive XAI report generated with {len(report_results['report_files'])} files")
            return report_results
            
        except Exception as e:
            logger.error(f"Error generating comprehensive report: {e}")
            return {'error': str(e)}
    
    def _analyze_single_model(self, model: Any, X: np.ndarray, 
                             feature_names: List[str], model_name: str) -> Dict[str, Any]:
        """Analyze a single model with all XAI methods"""
        try:
            model_results = {
                'model_name': model_name,
                'timestamp': datetime.now().isoformat(),
                'shap_results': None,
                'lime_results': None,
                'feature_importance': None,
                'group_analysis': None
            }
            
            # Determine model type
            model_type = self._detect_model_type(model, model_name)
            
            # Generate SHAP explanations
            try:
                if model_type == 'LSTM':
                    shap_results = self.shap_explainer.explain_lstm_model(
                        model, X, feature_names, model_name
                    )
                elif model_type == 'Transformer':
                    shap_results = self.shap_explainer.explain_transformer_model(
                        model, X, feature_names, model_name
                    )
                elif model_type == 'CNN+LSTM':
                    shap_results = self.shap_explainer.explain_cnn_lstm_model(
                        model, X, feature_names, model_name
                    )
                else:
                    # Fallback to general XAI explainer
                    shap_results = self.xai_explainer._generate_shap_explanations(
                        model, X, feature_names, model_name
                    )
                
                model_results['shap_results'] = shap_results
                
            except Exception as e:
                logger.warning(f"SHAP analysis failed for {model_name}: {e}")
                model_results['shap_results'] = {'error': str(e)}
            
            # Generate LIME explanations
            try:
                if model_type == 'LSTM':
                    lime_results = self.lime_explainer.explain_lstm_model(
                        model, X, feature_names, model_name, num_samples=5
                    )
                elif model_type == 'Transformer':
                    lime_results = self.lime_explainer.explain_transformer_model(
                        model, X, feature_names, model_name, num_samples=5
                    )
                elif model_type == 'CNN+LSTM':
                    lime_results = self.lime_explainer.explain_cnn_lstm_model(
                        model, X, feature_names, model_name, num_samples=5
                    )
                else:
                    # Fallback to general XAI explainer
                    lime_results = self.xai_explainer._generate_lime_explanations(
                        model, X, feature_names, model_name
                    )
                
                model_results['lime_results'] = lime_results
                
            except Exception as e:
                logger.warning(f"LIME analysis failed for {model_name}: {e}")
                model_results['lime_results'] = {'error': str(e)}
            
            # Generate feature importance
            try:
                importance_results = self.xai_explainer._generate_feature_importance(
                    model, X, feature_names, model_name
                )
                model_results['feature_importance'] = importance_results
                
            except Exception as e:
                logger.warning(f"Feature importance analysis failed for {model_name}: {e}")
                model_results['feature_importance'] = {'error': str(e)}
            
            # Generate group analysis
            try:
                if 'feature_importance' in model_results and model_results['feature_importance']:
                    if 'importance_scores' in model_results['feature_importance']:
                        importance_dict = dict(zip(
                            feature_names, 
                            model_results['feature_importance']['importance_scores']
                        ))
                        group_analysis = self.feature_grouper.analyze_group_importance(
                            importance_dict, feature_names
                        )
                        model_results['group_analysis'] = group_analysis
                        
            except Exception as e:
                logger.warning(f"Group analysis failed for {model_name}: {e}")
                model_results['group_analysis'] = {'error': str(e)}
            
            return model_results
            
        except Exception as e:
            logger.error(f"Error analyzing single model {model_name}: {e}")
            return {'error': str(e)}
    
    def _detect_model_type(self, model: Any, model_name: str) -> str:
        """Detect model type from model name or architecture"""
        model_name_lower = model_name.lower()
        
        if 'lstm' in model_name_lower and 'cnn' not in model_name_lower:
            return 'LSTM'
        elif 'transformer' in model_name_lower:
            return 'Transformer'
        elif 'cnn' in model_name_lower and 'lstm' in model_name_lower:
            return 'CNN+LSTM'
        else:
            # Try to detect from model architecture
            try:
                model_str = str(type(model)).lower()
                if 'lstm' in model_str and 'cnn' not in model_str:
                    return 'LSTM'
                elif 'transformer' in model_str:
                    return 'Transformer'
                elif 'cnn' in model_str and 'lstm' in model_str:
                    return 'CNN+LSTM'
            except:
                pass
            
            return 'Unknown'
    
    def _generate_comparison_analysis(self, model_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Generate comparison analysis across models"""
        try:
            comparison = {
                'timestamp': datetime.now().isoformat(),
                'models_compared': list(model_results.keys()),
                'feature_importance_comparison': {},
                'group_importance_comparison': {},
                'consensus_analysis': {},
                'model_performance_ranking': {}
            }
            
            # Compare feature importance across models
            all_features = set()
            for results in model_results.values():
                if 'feature_importance' in results and 'importance_scores' in results['feature_importance']:
                    all_features.update(results['feature_importance']['importance_scores'].keys())
            
            for feature in all_features:
                feature_importance_by_model = {}
                for model_name, results in model_results.items():
                    if 'feature_importance' in results and 'importance_scores' in results['feature_importance']:
                        importance_scores = results['feature_importance']['importance_scores']
                        if feature in importance_scores:
                            feature_importance_by_model[model_name] = importance_scores[feature]
                        else:
                            feature_importance_by_model[model_name] = 0.0
                    else:
                        feature_importance_by_model[model_name] = 0.0
                
                comparison['feature_importance_comparison'][feature] = feature_importance_by_model
            
            # Compare group importance across models
            all_groups = set()
            for results in model_results.values():
                if 'group_analysis' in results and 'normalized_group_importance' in results['group_analysis']:
                    all_groups.update(results['group_analysis']['normalized_group_importance'].keys())
            
            for group in all_groups:
                group_importance_by_model = {}
                for model_name, results in model_results.items():
                    if 'group_analysis' in results and 'normalized_group_importance' in results['group_analysis']:
                        group_importance = results['group_analysis']['normalized_group_importance']
                        group_importance_by_model[model_name] = group_importance.get(group, 0.0)
                    else:
                        group_importance_by_model[model_name] = 0.0
                
                comparison['group_importance_comparison'][group] = group_importance_by_model
            
            # Find consensus features
            consensus_threshold = 0.1
            consensus_features = []
            
            for feature, importance_by_model in comparison['feature_importance_comparison'].items():
                important_models = [model for model, importance in importance_by_model.items() 
                                  if importance > consensus_threshold]
                if len(important_models) > 1:
                    consensus_features.append({
                        'feature': feature,
                        'models': important_models,
                        'count': len(important_models),
                        'avg_importance': np.mean([importance_by_model[model] for model in important_models])
                    })
            
            # Sort by consensus count and average importance
            consensus_features.sort(key=lambda x: (x['count'], x['avg_importance']), reverse=True)
            comparison['consensus_analysis']['consensus_features'] = consensus_features
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error generating comparison analysis: {e}")
            return {'error': str(e)}
    
    def _find_consensus_features(self, model_results: Dict[str, Dict[str, Any]]) -> List[str]:
        """Find features that are important across multiple models"""
        try:
            feature_importance_counts = {}
            
            for model_name, results in model_results.items():
                if 'feature_importance' in results and 'importance_scores' in results['feature_importance']:
                    importance_scores = results['feature_importance']['importance_scores']
                    for feature, importance in importance_scores.items():
                        if importance > 0.1:  # Threshold for importance
                            if feature not in feature_importance_counts:
                                feature_importance_counts[feature] = 0
                            feature_importance_counts[feature] += 1
            
            # Features that appear in multiple models
            consensus_features = [feature for feature, count in feature_importance_counts.items() 
                               if count > 1]
            
            # Sort by count
            consensus_features.sort(key=lambda x: feature_importance_counts[x], reverse=True)
            
            return consensus_features
            
        except Exception as e:
            logger.error(f"Error finding consensus features: {e}")
            return []
    
    def _create_comprehensive_visualizations(self, report_results: Dict[str, Any]) -> List[str]:
        """Create comprehensive visualizations for the report"""
        try:
            viz_files = []
            
            # Model comparison heatmap
            viz1 = self._create_model_comparison_heatmap(report_results)
            if viz1:
                viz_files.append(viz1)
            
            # Consensus features plot
            viz2 = self._create_consensus_features_plot(report_results)
            if viz2:
                viz_files.append(viz2)
            
            # Group importance comparison
            viz3 = self._create_group_importance_comparison(report_results)
            if viz3:
                viz_files.append(viz3)
            
            return viz_files
            
        except Exception as e:
            logger.error(f"Error creating comprehensive visualizations: {e}")
            return []
    
    def _create_model_comparison_heatmap(self, report_results: Dict[str, Any]) -> str:
        """Create heatmap comparing models"""
        try:
            comparison = report_results.get('comparison_analysis', {})
            feature_comparison = comparison.get('feature_importance_comparison', {})
            
            if not feature_comparison:
                return ""
            
            # Prepare data for heatmap
            features = list(feature_comparison.keys())
            models = list(feature_comparison[features[0]].keys()) if features else []
            
            # Create matrix
            importance_matrix = np.zeros((len(features), len(models)))
            for i, feature in enumerate(features):
                for j, model in enumerate(models):
                    importance_matrix[i, j] = feature_comparison[feature].get(model, 0.0)
            
            # Create heatmap
            plt.figure(figsize=(12, 16))
            sns.heatmap(importance_matrix, 
                       xticklabels=models,
                       yticklabels=features,
                       cmap='YlOrRd', annot=True, fmt='.3f')
            plt.title('Feature Importance Comparison Across Models')
            plt.xlabel('Models')
            plt.ylabel('Features')
            plt.tight_layout()
            
            plot_file = f"{self.output_dir}/figs/model_comparison_heatmap_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_file
            
        except Exception as e:
            logger.error(f"Error creating model comparison heatmap: {e}")
            return ""
    
    def _create_consensus_features_plot(self, report_results: Dict[str, Any]) -> str:
        """Create plot of consensus features"""
        try:
            consensus_features = report_results.get('consensus_features', [])
            
            if not consensus_features:
                return ""
            
            # Create bar plot
            plt.figure(figsize=(12, 8))
            features = consensus_features[:15]  # Top 15 consensus features
            y_pos = np.arange(len(features))
            
            plt.barh(y_pos, [1] * len(features), color='skyblue', alpha=0.7)
            plt.yticks(y_pos, features)
            plt.xlabel('Consensus Count')
            plt.title('Consensus Features Across Models')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            
            plot_file = f"{self.output_dir}/figs/consensus_features_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_file
            
        except Exception as e:
            logger.error(f"Error creating consensus features plot: {e}")
            return ""
    
    def _create_group_importance_comparison(self, report_results: Dict[str, Any]) -> str:
        """Create group importance comparison plot"""
        try:
            comparison = report_results.get('comparison_analysis', {})
            group_comparison = comparison.get('group_importance_comparison', {})
            
            if not group_comparison:
                return ""
            
            # Prepare data
            groups = list(group_comparison.keys())
            models = list(group_comparison[groups[0]].keys()) if groups else []
            
            # Create grouped bar chart
            x = np.arange(len(groups))
            width = 0.35
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            for i, model in enumerate(models):
                values = [group_comparison[group].get(model, 0.0) for group in groups]
                ax.bar(x + i * width, values, width, label=model, alpha=0.8)
            
            ax.set_xlabel('Feature Groups')
            ax.set_ylabel('Importance')
            ax.set_title('Group Importance Comparison Across Models')
            ax.set_xticks(x + width / 2)
            ax.set_xticklabels(groups, rotation=45, ha='right')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plot_file = f"{self.output_dir}/figs/group_importance_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_file
            
        except Exception as e:
            logger.error(f"Error creating group importance comparison: {e}")
            return ""
    
    def _generate_html_report(self, report_results: Dict[str, Any]) -> str:
        """Generate comprehensive HTML report"""
        try:
            html_file = f"{self.output_dir}/reports/xai_comprehensive_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
            
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Comprehensive XAI Report</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; line-height: 1.6; }}
                    .header {{ background-color: #f0f0f0; padding: 20px; border-radius: 5px; margin-bottom: 20px; }}
                    .section {{ margin: 20px 0; padding: 15px; border: 1px solid #ddd; border-radius: 5px; }}
                    .model-section {{ background-color: #f9f9f9; margin: 10px 0; padding: 15px; border-radius: 3px; }}
                    .feature-list {{ background-color: #e7f3ff; padding: 10px; border-radius: 3px; margin: 5px 0; }}
                    .metric {{ display: inline-block; margin: 10px; padding: 10px; background-color: #e7f3ff; border-radius: 3px; }}
                    .consensus {{ background-color: #d4edda; padding: 10px; border-radius: 3px; margin: 5px 0; }}
                    .error {{ background-color: #f8d7da; padding: 10px; border-radius: 3px; margin: 5px 0; }}
                </style>
            </head>
            <body>
                <div class="header">
                    <h1>Comprehensive XAI Analysis Report</h1>
                    <p><strong>Generated:</strong> {report_results.get('timestamp', 'Unknown')}</p>
                    <p><strong>Models Analyzed:</strong> {', '.join(report_results.get('models_analyzed', []))}</p>
                    <p><strong>Data Shape:</strong> {report_results.get('data_shape', 'Unknown')}</p>
                    <p><strong>Total Features:</strong> {len(report_results.get('feature_names', []))}</p>
                </div>
            """
            
            # Model results section
            html_content += """
                <div class="section">
                    <h2>Model Analysis Results</h2>
            """
            
            for model_name, results in report_results.get('model_results', {}).items():
                html_content += f"""
                    <div class="model-section">
                        <h3>{model_name}</h3>
                """
                
                # SHAP results
                if 'shap_results' in results and 'error' not in results['shap_results']:
                    html_content += "<h4>SHAP Analysis</h4><p>✅ Completed successfully</p>"
                elif 'shap_results' in results:
                    html_content += f"<h4>SHAP Analysis</h4><div class='error'>❌ {results['shap_results'].get('error', 'Unknown error')}</div>"
                
                # LIME results
                if 'lime_results' in results and 'error' not in results['lime_results']:
                    html_content += "<h4>LIME Analysis</h4><p>✅ Completed successfully</p>"
                elif 'lime_results' in results:
                    html_content += f"<h4>LIME Analysis</h4><div class='error'>❌ {results['lime_results'].get('error', 'Unknown error')}</div>"
                
                # Feature importance
                if 'feature_importance' in results and 'error' not in results['feature_importance']:
                    importance_data = results['feature_importance']
                    if 'top_features' in importance_data:
                        html_content += "<h4>Top Features</h4><div class='feature-list'>"
                        for feature in importance_data['top_features'][:10]:
                            html_content += f"<p><strong>{feature['feature']}:</strong> {feature['importance']:.4f}</p>"
                        html_content += "</div>"
                elif 'feature_importance' in results:
                    html_content += f"<h4>Feature Importance</h4><div class='error'>❌ {results['feature_importance'].get('error', 'Unknown error')}</div>"
                
                html_content += "</div>"
            
            html_content += "</div>"
            
            # Consensus analysis section
            consensus_features = report_results.get('consensus_features', [])
            if consensus_features:
                html_content += f"""
                    <div class="section">
                        <h2>Consensus Features</h2>
                        <p>Features that are important across multiple models:</p>
                        <div class="consensus">
                """
                for feature in consensus_features[:10]:
                    html_content += f"<p>• {feature}</p>"
                html_content += "</div></div>"
            
            # Comparison analysis section
            comparison = report_results.get('comparison_analysis', {})
            if comparison and 'consensus_analysis' in comparison:
                consensus_analysis = comparison['consensus_analysis']
                if 'consensus_features' in consensus_analysis:
                    html_content += """
                        <div class="section">
                            <h2>Detailed Consensus Analysis</h2>
                    """
                    for feature_data in consensus_analysis['consensus_features'][:10]:
                        html_content += f"""
                            <div class="consensus">
                                <p><strong>{feature_data['feature']}</strong> - Important in {feature_data['count']} models</p>
                                <p>Models: {', '.join(feature_data['models'])}</p>
                                <p>Average Importance: {feature_data['avg_importance']:.4f}</p>
                            </div>
                        """
                    html_content += "</div>"
            
            # Report files section
            report_files = report_results.get('report_files', [])
            if report_files:
                html_content += """
                    <div class="section">
                        <h2>Generated Files</h2>
                        <ul>
                """
                for file_path in report_files:
                    filename = os.path.basename(file_path)
                    html_content += f"<li><a href='{file_path}'>{filename}</a></li>"
                html_content += "</ul></div>"
            
            html_content += """
            </body>
            </html>
            """
            
            # Save HTML report
            with open(html_file, 'w') as f:
                f.write(html_content)
            
            logger.info(f"HTML report saved to {html_file}")
            return html_file
            
        except Exception as e:
            logger.error(f"Error generating HTML report: {e}")
            return ""
    
    def _save_json_report(self, report_results: Dict[str, Any]) -> str:
        """Save comprehensive JSON report"""
        try:
            json_file = f"{self.output_dir}/reports/xai_comprehensive_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            with open(json_file, 'w') as f:
                json.dump(report_results, f, indent=2, default=str)
            
            logger.info(f"JSON report saved to {json_file}")
            return json_file
            
        except Exception as e:
            logger.error(f"Error saving JSON report: {e}")
            return ""

def main():
    """Test XAI report generation"""
    print("🧪 Testing XAI Report Generation...")
    
    # Create sample data
    np.random.seed(42)
    X = np.random.randn(50, 30, 10)
    feature_names = [f'feature_{i}' for i in range(10)]
    
    # Create sample models
    class SimpleLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(10, 16, batch_first=True)
            self.fc = nn.Linear(16, 1)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    class SimpleTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 1)
        
        def forward(self, x):
            return self.linear(x.mean(dim=1))
    
    models = {
        'lstm_model': SimpleLSTM(),
        'transformer_model': SimpleTransformer()
    }
    
    # Test report generator
    generator = XAIReportGenerator()
    results = generator.generate_comprehensive_report(models, X, feature_names)
    
    print("✅ XAI Report Generation test completed!")
    print(f"Report files generated: {len(results.get('report_files', []))}")

if __name__ == "__main__":
    main()




