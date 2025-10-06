"""
Feature Grouping and Analysis for XAI Module
Groups features by type and analyzes their importance patterns
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)

class FeatureGrouper:
    """Groups features by type and analyzes importance patterns"""
    
    def __init__(self, output_dir: str = "xai/outputs"):
        self.output_dir = output_dir
        
        # Define feature groups
        self.feature_groups = {
            'price_features': [
                'Open', 'High', 'Low', 'Close', 'Volume',
                'open', 'high', 'low', 'close', 'volume'
            ],
            'technical_indicators': [
                'SMA', 'EMA', 'RSI', 'MACD', 'BB', 'Bollinger',
                'sma', 'ema', 'rsi', 'macd', 'bb', 'bollinger',
                'SMA_20', 'SMA_50', 'RSI_14', 'MACD_12_26', 'BB_Upper', 'BB_Lower'
            ],
            'volatility_features': [
                'Volatility', 'volatility', 'Vol', 'vol',
                'Volatility_Clustering', 'volatility_clustering',
                'Returns', 'returns', 'Return', 'return'
            ],
            'sentiment_features': [
                'Sentiment', 'sentiment', 'Sentiment_Score', 'sentiment_score',
                'Sentiment_Count', 'sentiment_count', 'Tweet', 'tweet'
            ],
            'lag_features': [
                'Lag', 'lag', 'Close_Lag', 'close_lag',
                'Lag_1', 'Lag_3', 'Lag_5', 'Lag_10'
            ],
            'moving_averages': [
                'MA', 'ma', 'Moving_Average', 'moving_average',
                'Close_MA', 'close_ma', 'MA_7', 'MA_14', 'MA_30'
            ],
            'time_features': [
                'Day', 'Month', 'Quarter', 'Year', 'Week',
                'day', 'month', 'quarter', 'year', 'week',
                'DayOfWeek', 'Month', 'Quarter', 'IsMonthEnd', 'IsQuarterEnd'
            ],
            'statistical_features': [
                'Std', 'std', 'Standard_Deviation', 'standard_deviation',
                'Mean', 'mean', 'Variance', 'variance',
                'Close_Std', 'close_std'
            ]
        }
    
    def group_features(self, feature_names: List[str]) -> Dict[str, List[str]]:
        """Group features by type"""
        grouped_features = {group: [] for group in self.feature_groups.keys()}
        grouped_features['other'] = []
        
        for feature in feature_names:
            assigned = False
            for group_name, group_patterns in self.feature_groups.items():
                if any(pattern.lower() in feature.lower() for pattern in group_patterns):
                    grouped_features[group_name].append(feature)
                    assigned = True
                    break
            
            if not assigned:
                grouped_features['other'].append(feature)
        
        return grouped_features
    
    def analyze_group_importance(self, feature_importance: Dict[str, float], 
                                feature_names: List[str]) -> Dict[str, Any]:
        """Analyze importance by feature groups"""
        try:
            # Group features
            grouped_features = self.group_features(feature_names)
            
            # Calculate group importance
            group_importance = {}
            group_stats = {}
            
            for group_name, features in grouped_features.items():
                if not features:
                    group_importance[group_name] = 0.0
                    group_stats[group_name] = {
                        'count': 0,
                        'mean_importance': 0.0,
                        'max_importance': 0.0,
                        'min_importance': 0.0,
                        'std_importance': 0.0
                    }
                    continue
                
                # Get importance values for features in this group
                group_importances = []
                for feature in features:
                    if feature in feature_importance:
                        group_importances.append(feature_importance[feature])
                
                if group_importances:
                    group_importances = np.array(group_importances)
                    group_importance[group_name] = float(np.sum(group_importances))
                    
                    group_stats[group_name] = {
                        'count': len(group_importances),
                        'mean_importance': float(np.mean(group_importances)),
                        'max_importance': float(np.max(group_importances)),
                        'min_importance': float(np.min(group_importances)),
                        'std_importance': float(np.std(group_importances)),
                        'features': features
                    }
                else:
                    group_importance[group_name] = 0.0
                    group_stats[group_name] = {
                        'count': 0,
                        'mean_importance': 0.0,
                        'max_importance': 0.0,
                        'min_importance': 0.0,
                        'std_importance': 0.0,
                        'features': features
                    }
            
            # Normalize group importance
            total_importance = sum(group_importance.values())
            if total_importance > 0:
                normalized_group_importance = {
                    group: importance / total_importance 
                    for group, importance in group_importance.items()
                }
            else:
                normalized_group_importance = group_importance
            
            return {
                'group_importance': group_importance,
                'normalized_group_importance': normalized_group_importance,
                'group_stats': group_stats,
                'grouped_features': grouped_features
            }
            
        except Exception as e:
            logger.error(f"Error analyzing group importance: {e}")
            return {}
    
    def create_group_visualizations(self, group_analysis: Dict[str, Any], 
                                   model_name: str) -> List[str]:
        """Create visualizations for feature groups"""
        try:
            plots_created = []
            
            # Group importance bar chart
            plot1 = self._plot_group_importance(group_analysis, model_name)
            if plot1:
                plots_created.append(plot1)
            
            # Group statistics heatmap
            plot2 = self._plot_group_stats_heatmap(group_analysis, model_name)
            if plot2:
                plots_created.append(plot2)
            
            # Feature distribution by group
            plot3 = self._plot_feature_distribution(group_analysis, model_name)
            if plot3:
                plots_created.append(plot3)
            
            return plots_created
            
        except Exception as e:
            logger.error(f"Error creating group visualizations: {e}")
            return []
    
    def _plot_group_importance(self, group_analysis: Dict[str, Any], 
                              model_name: str) -> str:
        """Plot group importance bar chart"""
        try:
            group_importance = group_analysis.get('normalized_group_importance', {})
            
            # Sort groups by importance
            sorted_groups = sorted(group_importance.items(), key=lambda x: x[1], reverse=True)
            groups, importances = zip(*sorted_groups)
            
            plt.figure(figsize=(12, 8))
            bars = plt.bar(range(len(groups)), importances, color='skyblue', alpha=0.7)
            plt.xticks(range(len(groups)), groups, rotation=45, ha='right')
            plt.ylabel('Normalized Importance')
            plt.title(f'Feature Group Importance - {model_name}')
            plt.grid(True, alpha=0.3)
            
            # Add value labels on bars
            for bar, importance in zip(bars, importances):
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{importance:.3f}', ha='center', va='bottom')
            
            plt.tight_layout()
            plot_file = f"{self.output_dir}/figs/group_importance_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_file
            
        except Exception as e:
            logger.error(f"Error creating group importance plot: {e}")
            return ""
    
    def _plot_group_stats_heatmap(self, group_analysis: Dict[str, Any], 
                                 model_name: str) -> str:
        """Plot group statistics heatmap"""
        try:
            group_stats = group_analysis.get('group_stats', {})
            
            # Prepare data for heatmap
            stats_data = []
            group_names = []
            
            for group_name, stats in group_stats.items():
                if stats['count'] > 0:  # Only include groups with features
                    stats_data.append([
                        stats['count'],
                        stats['mean_importance'],
                        stats['max_importance'],
                        stats['min_importance'],
                        stats['std_importance']
                    ])
                    group_names.append(group_name)
            
            if not stats_data:
                return ""
            
            stats_data = np.array(stats_data)
            stat_labels = ['Count', 'Mean', 'Max', 'Min', 'Std']
            
            plt.figure(figsize=(10, 8))
            sns.heatmap(stats_data, 
                       xticklabels=stat_labels,
                       yticklabels=group_names,
                       annot=True, fmt='.3f', cmap='YlOrRd')
            plt.title(f'Feature Group Statistics - {model_name}')
            plt.xlabel('Statistics')
            plt.ylabel('Feature Groups')
            plt.tight_layout()
            
            plot_file = f"{self.output_dir}/figs/group_stats_heatmap_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_file
            
        except Exception as e:
            logger.error(f"Error creating group stats heatmap: {e}")
            return ""
    
    def _plot_feature_distribution(self, group_analysis: Dict[str, Any], 
                                  model_name: str) -> str:
        """Plot feature distribution by group"""
        try:
            grouped_features = group_analysis.get('grouped_features', {})
            
            # Count features in each group
            group_counts = {group: len(features) for group, features in grouped_features.items()}
            
            # Create pie chart
            plt.figure(figsize=(10, 8))
            groups = list(group_counts.keys())
            counts = list(group_counts.values())
            colors = plt.cm.Set3(np.linspace(0, 1, len(groups)))
            
            wedges, texts, autotexts = plt.pie(counts, labels=groups, autopct='%1.1f%%', 
                                              colors=colors, startangle=90)
            
            # Improve text appearance
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
            
            plt.title(f'Feature Distribution by Group - {model_name}')
            plt.axis('equal')
            plt.tight_layout()
            
            plot_file = f"{self.output_dir}/figs/feature_distribution_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close()
            
            return plot_file
            
        except Exception as e:
            logger.error(f"Error creating feature distribution plot: {e}")
            return ""
    
    def generate_group_report(self, group_analysis: Dict[str, Any], 
                            model_name: str) -> str:
        """Generate comprehensive group analysis report"""
        try:
            report_file = f"{self.output_dir}/group_analysis_{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            
            # Prepare report data
            report_data = {
                'model_name': model_name,
                'timestamp': datetime.now().isoformat(),
                'group_analysis': group_analysis,
                'summary': self._generate_group_summary(group_analysis)
            }
            
            # Save report
            import json
            with open(report_file, 'w') as f:
                json.dump(report_data, f, indent=2)
            
            logger.info(f"Group analysis report saved to {report_file}")
            return report_file
            
        except Exception as e:
            logger.error(f"Error generating group report: {e}")
            return ""
    
    def _generate_group_summary(self, group_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary of group analysis"""
        try:
            group_importance = group_analysis.get('normalized_group_importance', {})
            group_stats = group_analysis.get('group_stats', {})
            
            # Find most important group
            most_important_group = max(group_importance.items(), key=lambda x: x[1]) if group_importance else ('none', 0.0)
            
            # Count total features
            total_features = sum(stats['count'] for stats in group_stats.values())
            
            # Find group with most features
            largest_group = max(group_stats.items(), key=lambda x: x[1]['count']) if group_stats else ('none', {'count': 0})
            
            return {
                'most_important_group': {
                    'name': most_important_group[0],
                    'importance': most_important_group[1]
                },
                'largest_group': {
                    'name': largest_group[0],
                    'count': largest_group[1]['count']
                },
                'total_features': total_features,
                'total_groups': len([g for g in group_stats.values() if g['count'] > 0]),
                'group_diversity': len([g for g in group_importance.values() if g > 0.01])  # Groups with >1% importance
            }
            
        except Exception as e:
            logger.error(f"Error generating group summary: {e}")
            return {}
    
    def compare_models_groups(self, model_group_analyses: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        """Compare feature groups across multiple models"""
        try:
            comparison = {
                'timestamp': datetime.now().isoformat(),
                'models_compared': list(model_group_analyses.keys()),
                'group_comparison': {},
                'consensus_groups': [],
                'model_specific_groups': {}
            }
            
            # Collect all groups across models
            all_groups = set()
            for analysis in model_group_analyses.values():
                group_importance = analysis.get('normalized_group_importance', {})
                all_groups.update(group_importance.keys())
            
            # Compare group importance across models
            for group in all_groups:
                group_importances = {}
                for model_name, analysis in model_group_analyses.items():
                    group_importance = analysis.get('normalized_group_importance', {})
                    group_importances[model_name] = group_importance.get(group, 0.0)
                
                comparison['group_comparison'][group] = group_importances
            
            # Find consensus groups (important in multiple models)
            consensus_threshold = 0.1  # 10% importance threshold
            group_consensus = {}
            
            for group in all_groups:
                important_models = []
                for model_name, analysis in model_group_analyses.items():
                    group_importance = analysis.get('normalized_group_importance', {})
                    if group_importance.get(group, 0.0) > consensus_threshold:
                        important_models.append(model_name)
                
                if len(important_models) > 1:  # Important in more than one model
                    group_consensus[group] = {
                        'models': important_models,
                        'count': len(important_models)
                    }
            
            # Sort by consensus count
            comparison['consensus_groups'] = sorted(group_consensus.items(), 
                                                  key=lambda x: x[1]['count'], reverse=True)
            
            # Find model-specific groups
            for model_name, analysis in model_group_analyses.items():
                group_importance = analysis.get('normalized_group_importance', {})
                model_specific = []
                
                for group, importance in group_importance.items():
                    if importance > consensus_threshold:
                        # Check if this group is important in other models
                        other_models_importance = []
                        for other_model, other_analysis in model_group_analyses.items():
                            if other_model != model_name:
                                other_group_importance = other_analysis.get('normalized_group_importance', {})
                                other_models_importance.append(other_group_importance.get(group, 0.0))
                        
                        # If this group is not important in other models
                        if not any(imp > consensus_threshold for imp in other_models_importance):
                            model_specific.append(group)
                
                comparison['model_specific_groups'][model_name] = model_specific
            
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing models groups: {e}")
            return {}

def main():
    """Test feature grouping"""
    print("🧪 Testing Feature Grouping...")
    
    # Create sample feature names
    feature_names = [
        'Close', 'Volume', 'SMA_20', 'RSI_14', 'MACD_12_26',
        'Volatility', 'Sentiment_Score', 'Close_Lag_1', 'Close_MA_7',
        'DayOfWeek', 'Close_Std_7', 'feature_1', 'feature_2'
    ]
    
    # Create sample feature importance
    feature_importance = {name: np.random.random() for name in feature_names}
    
    # Test feature grouper
    grouper = FeatureGrouper()
    
    # Group features
    grouped_features = grouper.group_features(feature_names)
    print("Grouped features:", grouped_features)
    
    # Analyze group importance
    group_analysis = grouper.analyze_group_importance(feature_importance, feature_names)
    print("Group analysis keys:", list(group_analysis.keys()))
    
    # Create visualizations
    plots = grouper.create_group_visualizations(group_analysis, "test_model")
    print("Plots created:", plots)
    
    print("✅ Feature Grouping test completed!")

if __name__ == "__main__":
    main()




