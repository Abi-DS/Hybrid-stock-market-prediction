# Hybrid Deep Learning Stock Market Forecasting Framework

## Data Collection Pipeline

This repository contains a comprehensive data collection pipeline for building a hybrid deep learning stock market forecasting framework, specifically designed for the Indian market. The system collects data from multiple sources and prepares it for machine learning models.

## Features

### 🚀 **Multi-Source Data Collection**
- **NSE Data**: Historical stock prices from National Stock Exchange (India)
- **Global Markets**: Financial data from Yahoo Finance (Dow Jones, S&P 500, USD/INR, etc.)
- **Social Sentiment**: Twitter data for market sentiment analysis

### 🔧 **Advanced Data Processing**
- Automated data validation and cleaning
- Technical indicator calculation (RSI, MACD, Bollinger Bands, etc.)
- Date alignment across all datasets
- Comprehensive error handling and retry mechanisms

### 📊 **Data Quality Assurance**
- Data validation with configurable thresholds
- Missing value handling
- Duplicate detection and removal
- Data type consistency checks

### 💾 **Flexible Output Options**
- CSV file export with timestamped filenames
- Configurable output directories
- Comprehensive data summaries and statistics
- Detailed logging for debugging

### 🎯 **Comprehensive Data Preprocessing**
- **Data Cleaning**: Handle missing values, duplicates, and outliers
- **Column Standardization**: Unified naming across data sources
- **Data Merging**: Align financial and sentiment data on common dates
- **Feature Engineering**: Create technical indicators and derived features
- **Data Normalization**: MinMax, Standard, and Robust scaling options

### 🚀 **Advanced Feature Engineering**
- **Technical Indicators**: 50+ advanced indicators using TA-Lib
- **Market Microstructure**: High-Low spreads, price efficiency, volume analysis
- **Statistical Features**: Z-scores, percentiles, skewness, kurtosis, Hurst exponent
- **Time-based Features**: Cyclical encoding, market session indicators
- **Sentiment Features**: Tweet aggregation, engagement metrics, sentiment scores
- **Cross-asset Features**: Correlations, betas, relative strength, market breadth

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### 1. Clone the Repository
```bash
git clone <repository-url>
cd stock-market-forecasting
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Twitter API Setup (Optional)
To collect Twitter sentiment data, you'll need Twitter API credentials:

1. Go to [Twitter Developer Portal](https://developer.twitter.com/)
2. Create a new app and get your credentials
3. Update the credentials in your scripts

## Quick Start

### Testing the Pipeline

```bash
# Test the preprocessing pipeline with sample data
python test_preprocessing.py

# This will verify all components are working correctly
```

### Basic Usage

```python
from data_collector import main_data_collection_pipeline

# Run the basic pipeline
combined_data = main_data_collection_pipeline(
    start_date='2023-01-01',
    end_date='2024-01-01',
    tweet_count=100,
    api_credentials=None,  # No Twitter for basic usage
    save_to_file=True
)

# Access the data
nse_data = combined_data['nse_data']
yfinance_data = combined_data['yfinance_data']
tweets_data = combined_data['tweets_data']
```

### Enhanced Usage with Validation

```python
from enhanced_data_collector import EnhancedDataCollector

# Create enhanced collector
collector = EnhancedDataCollector()

# Run enhanced pipeline
combined_data = collector.run_complete_pipeline(
    start_date='2023-01-01',
    end_date='2024-01-01',
    tweet_count=100,
    api_credentials=twitter_credentials,
    save_to_file=True,
    output_dir='enhanced_output'
)
```

### Custom Configuration

```python
from config import NSE_SYMBOLS, YFINANCE_SYMBOLS

# Custom symbols
custom_nse = ['RELIANCE', 'TCS', 'HDFC']
custom_yfinance = ['^DJI', 'USDINR=X', 'GC=F']

# Use in collection
collector = EnhancedDataCollector()
nse_data = collector.collect_nse_data_with_retry(symbols=custom_nse)
```

## Data Preprocessing & Feature Engineering

### Complete Preprocessing Pipeline

```python
from integrated_preprocessing_demo import run_complete_pipeline

# Run the complete preprocessing and feature engineering pipeline
final_dataset = run_complete_pipeline(
    collected_data=collected_data,
    output_dir='final_processed_data',
    normalize=True,
    include_advanced_features=True
)

# The final dataset is ready for deep learning models
print(f"Final dataset: {len(final_dataset)} rows, {len(final_dataset.columns)} columns")
```

### Individual Preprocessing Components

```python
from data_preprocessor import DataPreprocessor
from feature_engineering import AdvancedFeatureEngineer

# Step 1: Data Preprocessing
preprocessor = DataPreprocessor()
preprocessed_data = preprocessor.run_complete_preprocessing(
    collected_data=collected_data,
    normalize=True,
    normalization_method='minmax'
)

# Step 2: Feature Engineering
feature_engineer = AdvancedFeatureEngineer()
final_dataset = feature_engineer.run_complete_feature_engineering(
    df=preprocessed_data,
    include_advanced_indicators=True,  # Requires TA-Lib
    include_microstructure=True,
    include_statistical=True,
    include_time_based=True,
    include_sentiment=True,
    include_cross_asset=True
)
```

### Feature Groups Available

- **Technical Indicators**: RSI, MACD, Bollinger Bands, ADX, AROON, CCI, Williams %R, Stochastic, ROC, Momentum, ATR, OBV, MFI, and more
- **Market Microstructure**: High-Low spreads, Price Efficiency Ratio, Volume-Price Trend, Price velocity/acceleration
- **Statistical Features**: Z-scores, percentiles, skewness, kurtosis, interquartile range, coefficient of variation, Hurst exponent
- **Time-based Features**: Day of week, month, quarter, year, cyclical encoding, market session indicators
- **Sentiment Features**: Tweet counts, engagement metrics, sentiment scores (placeholder for actual sentiment analysis)
- **Cross-asset Features**: Rolling correlations, betas, relative strength, market breadth indicators

## Configuration

### Main Configuration (`config.py`)

```python
# NSE Symbols
NSE_SYMBOLS = [
    'NIFTY 50',      # NIFTY 50 Index
    'RELIANCE',      # Reliance Industries
    'TCS',           # Tata Consultancy Services
    # ... more symbols
]

# yFinance Symbols
YFINANCE_SYMBOLS = [
    '^DJI',          # Dow Jones
    '^GSPC',         # S&P 500
    'USDINR=X',      # USD/INR Exchange Rate
    # ... more symbols
]

# Data Collection Settings
DEFAULT_START_DATE = '2023-01-01'
DEFAULT_END_DATE = None  # None means today
DEFAULT_TWEET_COUNT = 100
```

### Rate Limiting and Retry Settings

```python
# API Rate limiting
NSE_DELAY = 1          # Delay between NSE requests (seconds)
YFINANCE_DELAY = 0.5   # Delay between yfinance requests (seconds)
TWITTER_DELAY = 1      # Delay between Twitter requests (seconds)

# Error handling
MAX_RETRIES = 3        # Maximum retries for failed requests
RETRY_DELAY = 5        # Delay between retries (seconds)
```

## Data Structure

### Stock Data (NSE & yFinance)
Each symbol returns a DataFrame with the following columns:

| Column | Description |
|--------|-------------|
| `DATE` | Trading date |
| `OPEN` | Opening price |
| `HIGH` | Highest price of the day |
| `LOW` | Lowest price of the day |
| `CLOSE` | Closing price |
| `VOLUME` | Trading volume |
| `RETURN` | Daily return (calculated) |
| `SMA_5` | 5-day simple moving average |
| `RSI` | Relative Strength Index |
| `MACD` | MACD indicator |
| ... | Additional technical indicators |

### Twitter Data
DataFrame containing:

| Column | Description |
|--------|-------------|
| `query` | Search query used |
| `text` | Tweet content |
| `created_at` | Tweet creation time |
| `user` | Username |
| `user_followers` | User's follower count |
| `retweet_count` | Number of retweets |
| `favorite_count` | Number of likes |
| `tweet_id` | Unique tweet identifier |

## Output Structure

The system creates the following directory structure:

```
project_root/
├── data_output/                    # Basic pipeline output
│   ├── nse_RELIANCE_20241201_143022.csv
│   ├── nse_TCS_20241201_143022.csv
│   ├── yfinance_DJI_20241201_143022.csv
│   └── tweets_20241201_143022.csv
├── enhanced_data_output/           # Enhanced pipeline output
│   ├── nse_data_RELIANCE_20241201_143022.csv
│   ├── yfinance_data_DJI_20241201_143022.csv
│   └── tweets_data_20241201_143022.csv
├── logs/                          # Log files
│   ├── data_collection.log
│   └── enhanced_data_collection.log
└── config.py                      # Configuration file
```

## Examples

### Run All Examples
```bash
python example_usage.py
```

### Individual Examples
```python
# Basic data collection
python data_collector.py

# Enhanced data collection
python enhanced_data_collector.py

# Custom analysis
python -c "
from enhanced_data_collector import EnhancedDataCollector
collector = EnhancedDataCollector()
data = collector.collect_nse_data_with_retry(['RELIANCE', 'TCS'])
print(f'Collected data for: {list(data.keys())}')
"
```

## Error Handling

The system includes comprehensive error handling:

- **Import Errors**: Graceful fallback when packages aren't available
- **API Failures**: Automatic retry with exponential backoff
- **Data Validation**: Comprehensive checks for data quality
- **Rate Limiting**: Built-in delays to respect API limits
- **Logging**: Detailed logs for debugging and monitoring

## Logging

The system generates detailed logs:

- **File Logging**: Saved to timestamped log files
- **Console Output**: Real-time progress updates
- **Error Tracking**: Detailed error messages and stack traces
- **Performance Metrics**: Collection timing and statistics

## Performance Considerations

### Rate Limiting
- NSE: 1 second delay between requests
- yFinance: 0.5 second delay between requests
- Twitter: 1 second delay between requests

### Data Volume
- **NSE Data**: ~250 trading days per year per symbol
- **yFinance Data**: ~365 days per year per symbol
- **Twitter Data**: Configurable (default: 100 tweets per query)

### Memory Usage
- Stock data: ~50KB per symbol per year
- Twitter data: ~10KB per 100 tweets
- Total memory: Depends on symbols and date range

## Troubleshooting

### Common Issues

1. **Import Errors**
   ```bash
   pip install -r requirements.txt
   ```

2. **NSE Data Not Available**
   - Check internet connection
   - Verify symbol names
   - Check if market is open

3. **Twitter API Errors**
   - Verify API credentials
   - Check rate limits
   - Ensure app has appropriate permissions

4. **Data Validation Failures**
   - Check minimum data points requirement
   - Verify date ranges
   - Review log files for specific errors

### Debug Mode
Enable detailed logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Next Steps

### 1. Data Preprocessing
- Implement feature engineering
- Add more technical indicators
- Create time-series features

### 2. Sentiment Analysis
- Process Twitter text data
- Calculate sentiment scores
- Integrate with stock data

### 3. Machine Learning Models
- LSTM/GRU for time series
- Transformer models for sequence data
- Ensemble methods for prediction

### 4. Model Training Pipeline
- Data splitting strategies
- Cross-validation
- Hyperparameter tuning

### 5. Real-time Updates
- Scheduled data collection
- Streaming data integration
- Live prediction updates

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review log files
3. Open an issue on GitHub
4. Check the documentation

## Acknowledgments

- **NSE**: For Indian market data
- **Yahoo Finance**: For global financial data
- **Twitter**: For social sentiment data
- **Open Source Community**: For the libraries used in this project

---

**Note**: This is a data collection pipeline. The actual deep learning models and forecasting logic will be implemented in subsequent phases of the project.
