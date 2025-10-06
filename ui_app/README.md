# 📈 Hybrid Stock Forecasting Framework - Streamlit App

A comprehensive web application for real-time stock market analysis and prediction using advanced deep learning models.

## 🚀 Features

### Live Data Collection
- **NSE Data**: Real-time data from National Stock Exchange using nsepy
- **Yahoo Finance**: Global market data using yfinance
- **Twitter Sentiment**: Social media sentiment analysis using tweepy

### Advanced Models
- **LSTM**: Long Short-Term Memory neural networks
- **CNN+LSTM**: Hybrid convolutional and recurrent networks
- **Transformer**: Attention-based transformer models
- **Lightweight Transformer**: Efficient transformer variant
- **Ensemble**: Combination of all models for optimal accuracy

### Interactive Dashboard
- **Real-time Charts**: Interactive price, volume, sentiment, and volatility charts
- **Model Comparison**: Side-by-side model performance comparison
- **Metrics Dashboard**: Comprehensive performance metrics with gauge charts
- **Prediction Display**: Next-day price predictions with confidence scores

## 📁 File Structure

```
ui_app/
├── app.py                   # Main Streamlit application
├── requirements.txt         # Python dependencies
├── README.md               # This file
└── utils/
    ├── api_data.py         # Live data collection from APIs
    ├── preprocessing.py    # Data preprocessing and feature engineering
    ├── predictor.py        # Model loading and prediction
    └── visualizer.py       # Interactive charts and dashboards
```

## 🛠️ Installation

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Application**:
   ```bash
   streamlit run app.py
   ```

3. **Access the App**:
   Open your browser and go to `http://localhost:8501`

## 🎯 Usage

### 1. Select Stock Symbol
Choose from popular stocks:
- NIFTY 50, RELIANCE, TCS, HDFC, INFY, ICICIBANK (Indian stocks)
- AAPL, GOOGL, MSFT (US stocks)

### 2. Choose Date Range
Select start and end dates for data collection (up to 1 year recommended)

### 3. Select Data Sources
- **NSE Data**: Indian market data
- **Yahoo Finance**: Global market data
- **Twitter Sentiment**: Social media sentiment analysis

### 4. Choose Model Type
- **LSTM Only**: Basic LSTM neural network
- **LSTM + Sentiment**: LSTM with Twitter sentiment features
- **LSTM + Volatility**: LSTM with volatility modeling
- **Hybrid Ensemble**: Combination of all models

### 5. Load Data & Predict
- Click "Load Data" to fetch and process data
- Click "Predict" to get next-day price predictions

## 📊 Output Files

All outputs are saved in `sample_run_output/`:

```
sample_run_output/
├── datafiles/              # Raw API data
│   ├── nse_data.csv
│   ├── yfinance_data.csv
│   └── twitter_data.csv
├── processed/              # Processed datasets
│   └── processed_data.csv
├── predictions/            # Prediction results
│   └── latest_prediction.json
└── logs/                   # Application logs
    └── pipeline_run.log
```

## 🔧 Configuration

### API Credentials
The app uses demo credentials for demonstration. For production use:

1. **Twitter API**: Update credentials in `utils/api_data.py`
2. **NSE Data**: Uses nsepy (no credentials required)
3. **Yahoo Finance**: Uses yfinance (no credentials required)

### Model Checkpoints
Place trained model checkpoints in:
- `lstm_checkpoints/` for LSTM models
- `hybrid_checkpoints/` for hybrid models

## 📈 Model Performance

Default model performance metrics:

| Model | RMSE | MAE | R² | MAPE | Directional Accuracy |
|-------|------|-----|----|----- |-------------------|
| LSTM | 1.92 | 1.52 | 0.92 | 1.05% | 90.54% |
| CNN+LSTM | 1.81 | 1.45 | 0.93 | 1.00% | 90.31% |
| Transformer | 1.21 | 0.96 | 0.97 | 0.66% | 94.09% |
| Lightweight Transformer | 1.55 | 1.22 | 0.95 | 0.84% | 91.96% |

## 🚨 Troubleshooting

### Common Issues

1. **API Errors**: 
   - NSE API may be temporarily unavailable
   - Twitter API requires valid credentials
   - App will use synthetic data as fallback

2. **Model Loading Errors**:
   - Ensure model checkpoints exist
   - Check file paths in `utils/predictor.py`

3. **Data Processing Errors**:
   - Ensure sufficient data (minimum 30 days)
   - Check data quality and missing values

### Error Messages

- **"No data collected"**: Check data source selections
- **"Insufficient data"**: Increase date range
- **"Model loading error"**: Check checkpoint files

## 🔄 Integration with Existing Framework

This Streamlit app integrates with the existing hybrid forecasting framework:

- **Reuses existing modules**: `data_preprocessor.py`, `feature_engineering.py`, model classes
- **Compatible with checkpoints**: Works with trained model files
- **Extends functionality**: Adds web interface and real-time capabilities

## 📝 License

This project is part of the Hybrid Stock Forecasting Framework.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs in `sample_run_output/logs/`
3. Open an issue on GitHub
