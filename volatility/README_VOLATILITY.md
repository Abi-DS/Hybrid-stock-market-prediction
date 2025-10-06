# 📈 Volatility Modeling Module - GARCH/EGARCH/GJR-GARCH

## Overview

The Volatility Modeling Module provides comprehensive volatility analysis and forecasting using advanced GARCH family models for stock market data.

## 🚀 Features

### **GARCH Family Models**
- **GARCH(1,1)**: Standard Generalized Autoregressive Conditional Heteroskedasticity
- **EGARCH**: Exponential GARCH with asymmetric volatility
- **GJR-GARCH**: Glosten-Jagannathan-Runkle GARCH with leverage effects

### **Advanced Features**
- **Volatility Forecasting**: Multi-step ahead volatility predictions
- **Model Comparison**: AIC/BIC based model selection
- **Feature Engineering**: 20+ volatility-based features
- **Regime Detection**: K-means, quantile, and rolling percentile methods
- **Risk Metrics**: VaR, Expected Shortfall, Maximum Drawdown
- **Visualization**: Comprehensive volatility analysis plots

### **Fallback Support**
- **Basic Volatility Estimation**: When ARCH package is not available
- **EWMA Volatility**: Exponential Weighted Moving Average
- **Rolling Statistics**: Multiple time window volatility measures

## 📁 File Structure

```
volatility/
├── volatility_models.py      # Main GARCH/EGARCH/GJR-GARCH models
├── volatility_utils.py       # Feature engineering and analysis utilities
├── demo_volatility.py        # Demo script
├── requirements.txt          # Dependencies
├── README_VOLATILITY.md      # This file
└── outputs/                  # Generated outputs
    ├── models/              # Fitted model files
    ├── forecasts/           # Volatility forecasts
    ├── plots/              # Visualization plots
    └── reports/            # Analysis reports
```

## 🛠️ Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Verify Installation**:
   ```bash
   python demo_volatility.py
   ```

## 🎯 Usage

### **Basic Volatility Modeling**

```python
from volatility_models import VolatilityModeler
import pandas as pd

# Create sample data
data = pd.DataFrame({
    'Close': [100, 101, 99, 102, 98, ...],
    'Returns': [0, 0.01, -0.02, 0.03, -0.04, ...]
})

# Initialize modeler
modeler = VolatilityModeler()

# Prepare data
prepared_data = modeler.prepare_data(data, price_col='Close', return_col='Returns')

# Fit GARCH models
results = modeler.fit_garch_models(prepared_data['Returns'])

# Generate forecasts
forecast = modeler.forecast_volatility('GARCH', steps=10)

# Compare models
comparison = modeler.compare_models()

# Generate report
report = modeler.generate_volatility_report(prepared_data['Returns'])
```

### **Advanced Feature Engineering**

```python
from volatility_utils import VolatilityFeatureEngineer

# Initialize feature engineer
engineer = VolatilityFeatureEngineer()

# Calculate volatility features
data_with_features = engineer.calculate_volatility_features(data)

# Calculate volatility ratios
data_with_ratios = engineer.calculate_volatility_ratios(data_with_features)

# Detect volatility regimes
data_with_regimes = engineer.detect_volatility_regimes(data_with_ratios, method='kmeans')

# Calculate forecasts
data_with_forecasts = engineer.calculate_volatility_forecasts(data_with_regimes)
```

### **Risk Analysis**

```python
from volatility_utils import VolatilityAnalyzer

# Initialize analyzer
analyzer = VolatilityAnalyzer()

# Analyze volatility clustering
clustering = analyzer.analyze_volatility_clustering(returns)

# Calculate risk metrics
risk_metrics = analyzer.calculate_volatility_risk_metrics(returns)

# Create plots
plot_files = analyzer.plot_volatility_analysis(data)
```

## 📊 Model Details

### **GARCH(1,1) Model**
- **Equation**: σ²ₜ = ω + αε²ₜ₋₁ + βσ²ₜ₋₁
- **Parameters**: ω (constant), α (ARCH), β (GARCH)
- **Use Case**: Standard volatility clustering

### **EGARCH Model**
- **Equation**: log(σ²ₜ) = ω + α|εₜ₋₁/σₜ₋₁| + γ(εₜ₋₁/σₜ₋₁) + βlog(σ²ₜ₋₁)
- **Parameters**: ω, α, γ (asymmetry), β
- **Use Case**: Asymmetric volatility (leverage effects)

### **GJR-GARCH Model**
- **Equation**: σ²ₜ = ω + αε²ₜ₋₁ + γε²ₜ₋₁I(εₜ₋₁<0) + βσ²ₜ₋₁
- **Parameters**: ω, α, γ (leverage), β
- **Use Case**: Leverage effects in volatility

## 🔧 Configuration

### **Model Parameters**
- **GARCH**: p=1, q=1 (standard)
- **EGARCH**: p=1, q=1 (standard)
- **GJR-GARCH**: p=1, o=1, q=1 (standard)

### **Feature Engineering**
- **Volatility Windows**: 5, 10, 20, 30 days
- **Regime Methods**: kmeans, quantile, rolling
- **Forecast Horizons**: 1, 5, 10, 20 days

## 📈 Generated Features

### **Basic Volatility Features**
- `Volatility_5`, `Volatility_10`, `Volatility_20`, `Volatility_30`
- `Vol_Of_Vol_10`, `Vol_Of_Vol_20` (volatility of volatility)
- `Vol_Clustering_5`, `Vol_Clustering_10` (volatility clustering)

### **Advanced Features**
- `Vol_Ratio_5_20`, `Vol_Ratio_10_20` (volatility ratios)
- `Vol_Efficiency_5`, `Vol_Efficiency_10` (volatility efficiency)
- `Vol_Skewness_10`, `Vol_Kurtosis_10` (distribution moments)
- `Vol_Autocorr_5`, `Vol_Autocorr_10` (autocorrelation)

### **Regime Features**
- `Vol_Regime_KMeans` (K-means clustering)
- `Vol_Regime_Quantile` (quantile-based)
- `Vol_Regime_Rolling` (rolling percentile)

### **Forecast Features**
- `Vol_Forecast_MA_1`, `Vol_Forecast_MA_5` (moving average)
- `Vol_Forecast_EMA_1`, `Vol_Forecast_EMA_5` (exponential)
- `Vol_Forecast_Trend_1`, `Vol_Forecast_Trend_5` (linear trend)

## 📊 Output Files

### **Model Outputs**
- `*_forecast_*.json`: Volatility forecasts
- `model_comparison_*.json`: Model comparison results
- `volatility_report_*.json`: Comprehensive analysis report

### **Visualizations**
- `volatility_analysis_*.png`: Time series plots
- `model_comparison_*.png`: Model comparison plots
- `residuals_analysis_*.png`: Residuals analysis
- `volatility_distribution_*.png`: Distribution analysis

### **Data Files**
- `volatility_data_*.csv`: Processed volatility data
- `volatility_features_*.csv`: Feature-engineered data

## 🚨 Troubleshooting

### **Common Issues**

1. **ARCH Package Not Available**:
   ```bash
   pip install arch
   ```

2. **Memory Issues**: Reduce data size or use basic estimation

3. **Convergence Issues**: Try different starting values or model specifications

4. **Data Issues**: Ensure clean returns data without NaN/infinite values

### **Error Messages**

- `ARCH package not available`: Install arch package
- `Convergence failed`: Try different model parameters
- `Data contains NaN`: Clean data before modeling
- `Insufficient data`: Ensure minimum 100 observations

## 📚 Examples

### **Quick Start**
```bash
# Run demo
python demo_volatility.py

# Check outputs
ls volatility/outputs/
```

### **Integration with Main Pipeline**
```python
# In your main pipeline
from volatility_models import VolatilityModeler

# Add to your data processing
modeler = VolatilityModeler()
volatility_data = modeler.prepare_data(your_data)
volatility_results = modeler.fit_garch_models(volatility_data['Returns'])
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

**The Volatility Modeling Module provides state-of-the-art GARCH family models for your hybrid stock forecasting framework!** 🚀




