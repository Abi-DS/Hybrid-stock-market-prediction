# 🔍 XAI Module - Explainable AI for Hybrid Stock Forecasting

## Overview

The XAI (Explainable AI) module provides comprehensive explainability capabilities for the hybrid stock forecasting framework using SHAP, LIME, and feature grouping techniques.

## 🚀 Features

### **Core Explainability Methods**
- **SHAP (SHapley Additive exPlanations)**: Global and local explanations
- **LIME (Local Interpretable Model-agnostic Explanations)**: Local explanations
- **Feature Importance**: Permutation-based importance analysis
- **Feature Grouping**: Intelligent grouping and analysis of features

### **Model-Specific Support**
- **LSTM Models**: DeepExplainer with sequence-aware explanations
- **Transformer Models**: Attention-aware explanations
- **CNN+LSTM Models**: Hybrid architecture explanations
- **Generic Models**: KernelExplainer fallback

### **Comprehensive Analysis**
- **Multi-Model Comparison**: Compare explanations across models
- **Consensus Analysis**: Find features important across models
- **Group Analysis**: Analyze feature groups by type
- **Visualization**: Rich plots and charts
- **Report Generation**: HTML and JSON reports

## 📁 File Structure

```
xai/
├── xai_explainer.py          # Main XAI explainer
├── shap_utils.py             # SHAP-specific utilities
├── lime_utils.py             # LIME-specific utilities
├── feature_grouping.py       # Feature grouping and analysis
├── generate_xai_report.py    # Report generation system
├── xai_config.json          # Configuration file
├── requirements.txt         # Dependencies
├── demo_xai.py             # Demo script
├── README_XAI.md           # This file
└── outputs/                # Generated outputs
    ├── shap_values/        # SHAP values
    ├── lime_explanations/  # LIME explanations
    ├── feature_importance/ # Feature importance
    ├── figs/              # Visualization plots
    ├── reports/           # Generated reports
    └── data/              # Data files
```

## 🛠️ Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Installation**:
   ```bash
   python demo_xai.py
   ```

## 🎯 Usage

### **Basic Usage**

```python
from xai_explainer import XAIExplainer
import torch
import numpy as np

# Create sample data
X = np.random.randn(100, 30, 10)  # 100 samples, 30 timesteps, 10 features
feature_names = [f'feature_{i}' for i in range(10)]

# Create model
model = YourModel()

# Generate explanations
explainer = XAIExplainer()
results = explainer.explain_model(model, X, feature_names, "my_model")
```

### **Model-Specific Explanations**

```python
from shap_utils import SHAPExplainer
from lime_utils import LIMEExplainer

# SHAP explanations
shap_explainer = SHAPExplainer()
shap_results = shap_explainer.explain_lstm_model(model, X, feature_names, "lstm_model")

# LIME explanations
lime_explainer = LIMEExplainer()
lime_results = lime_explainer.explain_lstm_model(model, X, feature_names, "lstm_model")
```

### **Feature Grouping**

```python
from feature_grouping import FeatureGrouper

# Group features by type
grouper = FeatureGrouper()
grouped_features = grouper.group_features(feature_names)

# Analyze group importance
group_analysis = grouper.analyze_group_importance(feature_importance, feature_names)
```

### **Comprehensive Report**

```python
from generate_xai_report import XAIReportGenerator

# Create multiple models
models = {
    'lstm_model': lstm_model,
    'transformer_model': transformer_model,
    'cnn_lstm_model': cnn_lstm_model
}

# Generate comprehensive report
generator = XAIReportGenerator()
results = generator.generate_comprehensive_report(models, X, feature_names)
```

## 📊 Output Files

### **SHAP Outputs**
- `shap_values_*.npz`: SHAP values for each model
- `shap_summary_*.png`: Summary plots
- `shap_bar_*.png`: Feature importance bars
- `shap_waterfall_*.png`: Waterfall plots

### **LIME Outputs**
- `lime_explanations_*.json`: LIME explanations
- `lime_heatmap_*.png`: Feature importance heatmaps
- `lime_prediction_score_*.png`: Prediction vs score plots
- `lime_top_features_*.png`: Top features plots

### **Feature Analysis**
- `feature_importance_*.csv`: Feature importance scores
- `feature_importance_*.png`: Importance plots
- `group_analysis_*.json`: Group analysis results

### **Reports**
- `xai_comprehensive_report_*.html`: Interactive HTML report
- `xai_comprehensive_report_*.json`: Detailed JSON report
- `model_comparison_*.png`: Model comparison visualizations

## ⚙️ Configuration

Edit `xai_config.json` to customize:

```json
{
  "xai_settings": {
    "enable_shap": true,
    "enable_lime": true,
    "enable_visualizations": true
  },
  "shap_settings": {
    "background_samples": 10,
    "max_features": 20
  },
  "lime_settings": {
    "num_samples": 5,
    "num_features": 15
  }
}
```

## 🔧 Model-Specific Settings

### **LSTM Models**
- Uses DeepExplainer
- Sequence-aware explanations
- Background samples: 10
- Max features: 15

### **Transformer Models**
- Uses DeepExplainer
- Attention-aware explanations
- Background samples: 10
- Max features: 20

### **CNN+LSTM Models**
- Uses DeepExplainer
- Hybrid architecture explanations
- Background samples: 10
- Max features: 18

## 📈 Feature Groups

The module automatically groups features into categories:

- **Price Features**: Open, High, Low, Close, Volume
- **Technical Indicators**: SMA, EMA, RSI, MACD, Bollinger Bands
- **Volatility Features**: Volatility, Returns, Volatility Clustering
- **Sentiment Features**: Sentiment Score, Sentiment Count
- **Lag Features**: Close_Lag_1, Close_Lag_3, etc.
- **Moving Averages**: Close_MA_7, Close_MA_14, etc.
- **Time Features**: DayOfWeek, Month, Quarter
- **Statistical Features**: Standard Deviation, Mean, Variance

## 🎨 Visualizations

### **SHAP Plots**
- Summary plots showing feature importance
- Bar plots for feature ranking
- Waterfall plots for individual predictions
- Heatmaps for sequence data

### **LIME Plots**
- Feature importance heatmaps
- Prediction vs explanation score plots
- Top features across samples
- Local explanation visualizations

### **Group Analysis**
- Group importance bar charts
- Group statistics heatmaps
- Feature distribution pie charts
- Model comparison plots

## 🚨 Troubleshooting

### **Common Issues**

1. **SHAP Installation**:
   ```bash
   pip install shap
   ```

2. **LIME Installation**:
   ```bash
   pip install lime
   ```

3. **Memory Issues**: Reduce `background_samples` in config

4. **Slow Performance**: Reduce `num_samples` for LIME

### **Error Messages**

- `SHAP not available`: Install SHAP package
- `LIME not available`: Install LIME package
- `CUDA out of memory`: Reduce batch size or use CPU
- `Feature not found`: Check feature names match exactly

## 📚 Examples

### **Quick Start**
```bash
# Run demo
python demo_xai.py

# Check outputs
ls xai/outputs/
```

### **Integration with Streamlit**
```python
# In your Streamlit app
from xai_explainer import XAIExplainer

explainer = XAIExplainer()
results = explainer.explain_model(model, X, feature_names, "streamlit_model")

# Display in Streamlit
st.plotly_chart(create_shap_plot(results['shap_explanations']))
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 License

This project is part of the Hybrid Stock Forecasting Framework.

## 🆘 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the demo script
3. Check the generated logs
4. Open an issue on GitHub

---

**The XAI module provides comprehensive explainability for your hybrid stock forecasting models!** 🚀




