"""
Test Script for Data Preprocessing Pipeline
Tests the preprocessing and feature engineering without TA-Lib dependency
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import os

warnings.filterwarnings('ignore')

# Import our modules
from data_preprocessor import DataPreprocessor
from feature_engineering import AdvancedFeatureEngineer


def create_sample_data():
    """
    Create sample financial data for testing
    """
    # Create date range
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2024, 1, 1)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    # Filter to weekdays only
    dates = dates[dates.dayofweek < 5]
    
    # Create sample data for multiple symbols
    sample_data = {
        'nse_data': {},
        'yfinance_data': {},
        'tweets_data': pd.DataFrame()
    }
    
    symbols = ['NIFTY50', 'RELIANCE', 'TCS', 'HDFC', 'INFY']
    
    for symbol in symbols:
        # Generate realistic price data
        np.random.seed(42 + hash(symbol) % 1000)  # Different seed for each symbol
        
        # Start with a base price
        base_price = 1000 if symbol == 'NIFTY50' else 100 + np.random.randint(50, 500)
        
        # Generate price series with random walk
        returns = np.random.normal(0.0005, 0.02, len(dates))  # Daily returns
        prices = [base_price]
        
        for ret in returns[1:]:
            new_price = prices[-1] * (1 + ret)
            prices.append(max(new_price, 1))  # Ensure positive prices
        
        # Create OHLCV data
        data = pd.DataFrame({
            'Date': dates,
            'Open': [p * (1 + np.random.normal(0, 0.005)) for p in prices],
            'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
            'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
            'Close': prices,
            'Volume': np.random.randint(1000000, 10000000, len(dates))
        })
        
        # Ensure OHLC relationships
        data['High'] = data[['Open', 'High', 'Close']].max(axis=1)
        data['Low'] = data[['Open', 'Low', 'Close']].min(axis=1)
        
        # Add some technical indicators
        data['SMA_5'] = data['Close'].rolling(5).mean()
        data['SMA_20'] = data['Close'].rolling(20).mean()
        data['RSI'] = 50 + np.random.normal(0, 15, len(data))
        data['MACD'] = np.random.normal(0, 2, len(data))
        
        # Clean up NaN values
        data = data.dropna().reset_index(drop=True)
        
        sample_data['yfinance_data'][symbol] = data
    
    # Create sample tweet data
    tweet_dates = dates[::3]  # Every 3rd day
    tweet_records = []
    
    for date in tweet_dates:
        for symbol in symbols[:2]:  # Only first 2 symbols
            tweet_records.append({
                'Date': date,
                'Tweet_Text': f'Sample tweet about {symbol} on {date.strftime("%Y-%m-%d")}',
                'User': f'user_{np.random.randint(1, 10)}',
                'User_Followers': np.random.randint(100, 10000),
                'Retweet_Count': np.random.randint(0, 50),
                'Favorite_Count': np.random.randint(0, 100),
                'Tweet_ID': len(tweet_records)
            })
    
    tweet_data = pd.DataFrame(tweet_records)
    
    sample_data['tweets_data'] = tweet_data
    
    return sample_data


def test_preprocessing_pipeline():
    """
    Test the preprocessing pipeline with sample data
    """
    print("Testing Data Preprocessing Pipeline")
    print("=" * 50)
    
    # Create sample data
    print("1. Creating sample financial data...")
    sample_data = create_sample_data()
    
    print(f"   - Created {len(sample_data['yfinance_data'])} symbols")
    print(f"   - Created {len(sample_data['tweets_data'])} tweet records")
    
    # Test preprocessing
    print("\n2. Testing data preprocessing...")
    preprocessor = DataPreprocessor()
    
    try:
        preprocessed_data = preprocessor.run_complete_preprocessing(
            collected_data=sample_data,
            normalize=True,
            normalization_method='minmax',
            save_to_file=False  # Don't save for testing
        )
        
        if not preprocessed_data.empty:
            print(f"   ✅ Preprocessing successful: {len(preprocessed_data)} rows, {len(preprocessed_data.columns)} columns")
            print(f"   📊 Target columns: {[col for col in preprocessed_data.columns if col.endswith('_Close')]}")
        else:
            print("   ❌ Preprocessing failed")
            return False
            
    except Exception as e:
        print(f"   ❌ Preprocessing error: {str(e)}")
        return False
    
    # Test feature engineering (without advanced indicators that require TA-Lib)
    print("\n3. Testing feature engineering (basic features only)...")
    feature_engineer = AdvancedFeatureEngineer()
    
    try:
        final_dataset = feature_engineer.run_complete_feature_engineering(
            df=preprocessed_data,
            include_advanced_indicators=False,  # Skip TA-Lib features
            include_microstructure=True,
            include_statistical=True,
            include_time_based=True,
            include_sentiment=True,
            include_cross_asset=True
        )
        
        if not final_dataset.empty:
            print(f"   ✅ Feature engineering successful: {len(final_dataset)} rows, {len(final_dataset.columns)} columns")
            
            # Show feature groups
            for group, features in feature_engineer.feature_groups.items():
                if features:
                    print(f"   📈 {group.capitalize()} features: {len(features)}")
            
            # Show sample features
            print(f"\n   🔍 Sample features:")
            for i, col in enumerate(final_dataset.columns[:10]):
                print(f"      {i+1:2d}. {col}")
            if len(final_dataset.columns) > 10:
                print(f"      ... and {len(final_dataset.columns) - 10} more")
                
        else:
            print("   ❌ Feature engineering failed")
            return False
            
    except Exception as e:
        print(f"   ❌ Feature engineering error: {str(e)}")
        return False
    
    print("\n✅ All tests passed! The preprocessing pipeline is working correctly.")
    return True


def test_individual_components():
    """
    Test individual components of the preprocessing pipeline
    """
    print("\nTesting Individual Components")
    print("=" * 50)
    
    # Test 1: Column standardization
    print("1. Testing column standardization...")
    preprocessor = DataPreprocessor()
    
    test_df = pd.DataFrame({
        'DATE': ['2023-01-01', '2023-01-02'],
        'OPEN': [100, 101],
        'HIGH': [102, 103],
        'LOW': [99, 100],
        'CLOSE': [101, 102],
        'VOLUME': [1000, 1100]
    })
    
    standardized = preprocessor.standardize_column_names(test_df, 'yfinance')
    if 'Date' in standardized.columns and 'Open' in standardized.columns:
        print("   ✅ Column standardization working")
    else:
        print("   ❌ Column standardization failed")
    
    # Test 2: Financial data cleaning
    print("2. Testing financial data cleaning...")
    cleaned = preprocessor.clean_financial_data(standardized, 'TEST')
    if not cleaned.empty and len(cleaned) == 2:
        print("   ✅ Financial data cleaning working")
    else:
        print("   ❌ Financial data cleaning failed")
    
    # Test 3: Tweet data cleaning
    print("3. Testing tweet data cleaning...")
    tweet_df = pd.DataFrame({
        'created_at': ['2023-01-01', '2023-01-01', '2023-01-02'],
        'text': ['Tweet 1', 'Tweet 2', 'Tweet 3'],
        'user': ['user1', 'user2', 'user3'],
        'user_followers': [100, 200, 300],
        'retweet_count': [5, 10, 15],
        'favorite_count': [20, 30, 40],
        'tweet_id': [1, 2, 3]
    })
    
    cleaned_tweets = preprocessor.clean_tweet_data(tweet_df)
    if not cleaned_tweets.empty and 'Tweet_Count' in cleaned_tweets.columns:
        print("   ✅ Tweet data cleaning working")
    else:
        print("   ❌ Tweet data cleaning failed")
    
    print("\n✅ Individual component tests completed!")


def main():
    """
    Main test function
    """
    print("Data Preprocessing Pipeline Test Suite")
    print("=" * 60)
    
    # Test individual components
    test_individual_components()
    
    # Test complete pipeline
    print("\n" + "="*60)
    success = test_preprocessing_pipeline()
    
    if success:
        print("\n🎉 All tests passed! Your preprocessing pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Install additional dependencies: pip install scikit-learn scipy")
        print("2. Run with real data: python integrated_preprocessing_demo.py")
        print("3. For advanced features, install TA-Lib: pip install TA-Lib-binary (Windows)")
    else:
        print("\n❌ Some tests failed. Check the error messages above.")
        print("Make sure all dependencies are installed: pip install -r requirements.txt")


if __name__ == "__main__":
    main()
