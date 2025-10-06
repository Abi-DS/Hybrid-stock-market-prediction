# Model Comparison and Visualization Dashboard

## 🎯 Overview

This module provides comprehensive model comparison and visualization capabilities for the hybrid stock forecasting framework. It allows you to evaluate multiple trained models, create ensemble predictions, and generate interactive dashboards for analysis.

## 📁 Module Structure

```
comparison_dashboard/
├── model_comparison.py          # Core model evaluation and comparison
├── fusion_ensemble.py           # Advanced ensemble methods
├── visualization_dashboard.py   # Interactive visualization dashboard
├── comparison_config.json       # Configuration file
├── requirements.txt            # Dependencies
├── README_COMPARISON.md        # This documentation
└── logs/                       # Log files
    └── comparison_run.log
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r comparison_dashboard/requirements.txt

# Or install specific packages
pip install pandas numpy scikit-learn matplotlib seaborn plotly torch
```

### 2. Basic Usage

```bash
# Run model comparison with default settings
python comparison_dashboard/model_comparison.py

# Run with custom configuration
python comparison_dashboard/model_comparison.py --config custom_config.json

# Run with specific ensemble method
python comparison_dashboard/model_comparison.py --ensemble stacking

# Generate visualization dashboard
python comparison_dashboard/visualization_dashboard.py
```

### 3. Python API Usage

```python
from comparison_dashboard.model_comparison import ModelEvaluator
from comparison_dashboard.fusion_ensemble import EnsembleFusion
from comparison_dashboard.visualization_dashboard import VisualizationDashboard

# Initialize evaluator
evaluator = ModelEvaluator("comparison_dashboard/comparison_config.json")

# Load and evaluate models
evaluator.load_models()
evaluator.evaluate_all_models()

# Create ensemble
evaluator.create_ensemble("weighted")

# Save results
saved_files = evaluator.save_results()

# Create dashboard
dashboard = VisualizationDashboard()
dashboard_file = dashboard.create_comprehensive_dashboard()
```

## 📊 Features

### Model Evaluation
- **Multiple Metrics**: RMSE, MAE, R², MAPE, Directional Accuracy, Sharpe Ratio
- **Time Series Validation**: Proper chronological train/test splits
- **Model Loading**: Automatic loading of trained model checkpoints
- **Error Analysis**: Comprehensive residual analysis and diagnostics

### Ensemble Methods
- **Simple Average**: Basic equal-weight averaging
- **Weighted Average**: Performance-based weighting (inverse RMSE)
- **Stacking**: Meta-learning with Ridge, Lasso, Random Forest, Gradient Boosting
- **Dynamic Weighting**: Time-varying weights based on recent performance
- **Bayesian Model Averaging**: Probabilistic ensemble with likelihood weighting

### Visualization Dashboard
- **Interactive Plots**: Plotly-based interactive visualizations
- **Multiple Views**: Metrics summary, predictions vs actual, error analysis
- **Volatility & Sentiment**: Integration with volatility and sentiment features
- **Rolling Analysis**: Time-varying performance metrics
- **Model Ranking**: Heatmap visualization of model performance across metrics
- **Export Options**: HTML, PNG, PDF export capabilities

## ⚙️ Configuration

### Configuration File (`comparison_config.json`)

```json
{
  "models_to_include": ["lstm", "attention_lstm", "cnn_lstm", "transformer", "lightweight_transformer"],
  "ensemble_method": "weighted",
  "test_window": {
    "start_date": "2023-01-01",
    "end_date": "2023-12-31"
  },
  "model_paths": {
    "lstm": "hybrid_model_checkpoints/lstm/best_lstm_model.pth",
    "attention_lstm": "hybrid_model_checkpoints/attention_lstm/best_attention_lstm_model.pth"
  },
  "data_path": "final_with_volatility_*.csv",
  "sequence_length": 30,
  "target_column": "Close"
}
```

### Key Configuration Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `models_to_include` | List of models to evaluate | All available models |
| `ensemble_method` | Default ensemble method | "weighted" |
| `test_window` | Date range for evaluation | Last year of data |
| `model_paths` | Paths to model checkpoints | Auto-detected |
| `data_path` | Path to test data | "final_with_volatility_*.csv" |
| `sequence_length` | Input sequence length | 30 |
| `target_column` | Target variable name | "Close" |

## 📈 Output Files

### Generated Files

1. **`metrics_summary_*.csv`** - Model performance metrics
2. **`metrics_summary_*.json`** - Metrics in JSON format
3. **`predictions_comparison_*.csv`** - All model predictions vs actual
4. **`comparison_config_*.json`** - Configuration used for the run
5. **`dashboard_report_*.html`** - Interactive HTML dashboard

### Metrics Included

- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of Determination
- **MAPE**: Mean Absolute Percentage Error
- **Directional Accuracy**: Percentage of correct direction predictions
- **Sharpe Ratio**: Risk-adjusted return metric

## 🔧 Advanced Usage

### Custom Ensemble Methods

```python
from comparison_dashboard.fusion_ensemble import EnsembleFusion

# Initialize with predictions
ensemble = EnsembleFusion(models, predictions)

# Create different ensemble types
simple_pred = ensemble.simple_average()
weighted_pred = ensemble.weighted_average()
stacking_pred, meta_model = ensemble.stacking_ensemble(actual, "ridge")
dynamic_pred = ensemble.dynamic_weighting(actual, window_size=30)
bma_pred = ensemble.bayesian_model_averaging(actual)
```

### Custom Visualization

```python
from comparison_dashboard.visualization_dashboard import VisualizationDashboard

dashboard = VisualizationDashboard("path/to/results")

# Create individual plots
metrics_plot = dashboard.create_metrics_summary_plot()
predictions_plot = dashboard.create_predictions_plot()
residuals_plot = dashboard.create_residuals_plot()

# Create comprehensive dashboard
dashboard_file = dashboard.create_comprehensive_dashboard()
```

### Model-Specific Evaluation

```python
# Evaluate specific models only
evaluator = ModelEvaluator()
evaluator.config['models_to_include'] = ['lstm', 'transformer']
evaluator.load_models()
evaluator.evaluate_all_models()
```

## 📊 Dashboard Features

### Interactive Tabs

1. **📊 Metrics Summary**
   - Performance metrics table
   - Bar charts comparing models
   - Best/worst performing models

2. **📈 Predictions vs Actual**
   - Time series plot with all models
   - Interactive legend for model selection
   - Zoom and pan capabilities

3. **🔍 Error Analysis**
   - Residual distributions
   - Residuals vs predictions scatter
   - Q-Q plots for normality testing

4. **⚡ Volatility & Sentiment**
   - Price, volatility, and sentiment overlay
   - Correlation analysis
   - Market regime identification

5. **📊 Rolling Error Analysis**
   - Time-varying RMSE
   - Model stability over time
   - Performance trends

6. **🏆 Model Ranking**
   - Heatmap of model rankings
   - Multi-metric comparison
   - Best overall model identification

## 🚨 Troubleshooting

### Common Issues

1. **Model Loading Errors**
   ```bash
   # Check if model checkpoints exist
   ls hybrid_model_checkpoints/*/best_*_model.pth
   
   # Verify model paths in config
   python -c "import json; print(json.load(open('comparison_config.json'))['model_paths'])"
   ```

2. **Data Loading Issues**
   ```bash
   # Check if data files exist
   ls final_with_volatility_*.csv
   
   # Verify data format
   python -c "import pandas as pd; print(pd.read_csv('final_with_volatility_*.csv').head())"
   ```

3. **Visualization Errors**
   ```bash
   # Install plotly
   pip install plotly>=5.0.0
   
   # Check browser compatibility
   python -c "import plotly; print(plotly.__version__)"
   ```

### Performance Optimization

1. **Memory Usage**
   - Reduce sequence length for large datasets
   - Use subset of models for initial testing
   - Process data in chunks for very large datasets

2. **Speed Optimization**
   - Use GPU if available (`device: "cuda"`)
   - Reduce number of ensemble methods
   - Limit visualization data points

## 📚 Examples

### Example 1: Basic Model Comparison

```bash
# Run comparison with default settings
python comparison_dashboard/model_comparison.py

# View results
ls comparison_dashboard/outputs/
```

### Example 2: Custom Ensemble Analysis

```python
from comparison_dashboard.model_comparison import ModelEvaluator

# Load models and data
evaluator = ModelEvaluator()
evaluator.load_models()
evaluator.evaluate_all_models()

# Create multiple ensemble types
evaluator.create_ensemble("simple")
evaluator.create_ensemble("weighted") 
evaluator.create_ensemble("stacking")

# Save all results
evaluator.save_results()
```

### Example 3: Interactive Dashboard

```python
from comparison_dashboard.visualization_dashboard import VisualizationDashboard

# Create dashboard
dashboard = VisualizationDashboard("comparison_dashboard/outputs")
dashboard_file = dashboard.create_comprehensive_dashboard()

print(f"Dashboard created: {dashboard_file}")
print("Open in browser to view interactive plots")
```

## 🔄 Integration with Forecasting Pipeline

### Using Results in Trading Strategies

```python
# Load ensemble predictions
predictions_df = pd.read_csv("comparison_dashboard/outputs/predictions_comparison_*.csv", index_col=0)

# Use ensemble predictions for trading signals
ensemble_pred = predictions_df['ensemble']
actual = predictions_df['Actual']

# Calculate trading signals
signal = np.where(ensemble_pred > actual, 1, -1)  # Buy if predicted > actual
```

### Model Selection for Production

```python
# Load metrics
metrics_df = pd.read_csv("comparison_dashboard/outputs/metrics_summary_*.csv", index_col=0)

# Select best model based on multiple criteria
best_model = metrics_df.loc[
    (metrics_df['RMSE'] == metrics_df['RMSE'].min()) &
    (metrics_df['Directional_Accuracy'] > 60)
].index[0]

print(f"Best model for production: {best_model}")
```

## 📞 Support

### Getting Help

1. **Check Logs**: `comparison_dashboard/logs/comparison_run.log`
2. **Verify Configuration**: Ensure all paths and parameters are correct
3. **Test Individual Components**: Run each module separately to isolate issues

### Contributing

1. **Add New Ensemble Methods**: Extend `EnsembleFusion` class
2. **Add New Visualizations**: Extend `VisualizationDashboard` class
3. **Add New Metrics**: Modify evaluation functions in `ModelEvaluator`

## 📝 Changelog

### Version 1.0 (September 6, 2025)
- ✅ Initial release
- ✅ Model evaluation and comparison
- ✅ Multiple ensemble methods
- ✅ Interactive visualization dashboard
- ✅ Comprehensive documentation

---

**Author**: AI Assistant  
**Date**: September 6, 2025  
**Version**: 1.0



