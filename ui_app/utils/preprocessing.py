"""
Preprocessing Module for Streamlit App
Reuses existing data_preprocessor.py and feature_engineering.py modules
"""

import os
import sys
import pandas as pd
import numpy as np
import logging
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# Import existing modules
try:
    from data_preprocessor import DataPreprocessor
    from feature_engineering import AdvancedFeatureEngineer
    from nlp.sentiment_pipeline import SentimentPipeline
    EXISTING_MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Some existing modules not available: {e}")
    EXISTING_MODULES_AVAILABLE = False

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StreamlitDataProcessor:
    """Streamlit-specific data processor that reuses existing modules"""
    
    def __init__(self):
        self.data_preprocessor = DataPreprocessor() if EXISTING_MODULES_AVAILABLE else None
        self.feature_engineer = AdvancedFeatureEngineer() if EXISTING_MODULES_AVAILABLE else None
        self.sentiment_pipeline = SentimentPipeline() if EXISTING_MODULES_AVAILABLE else None
        
    def merge_datasets(self, data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Merge datasets from different sources using existing DataPreprocessor"""
        if not self.data_preprocessor:
            return self._simple_merge(data_dict)
        
        try:
            # Convert dict to list for existing merge_datasets method
            datasets = list(data_dict.values())
            merged_data = self.data_preprocessor.merge_datasets(datasets)
            logger.info(f"Datasets merged using existing DataPreprocessor: {merged_data.shape}")
            return merged_data
        except Exception as e:
            logger.warning(f"Error using existing merge method: {e}. Using simple merge.")
            return self._simple_merge(data_dict)
    
    def _simple_merge(self, data_dict: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Simple merge fallback when existing modules not available"""
        datasets = []
        for source, df in data_dict.items():
            if 'Date' in df.columns:
                df_copy = df.copy()
                df_copy['Source'] = source
                # Ensure Date column is datetime and timezone-naive
                df_copy['Date'] = pd.to_datetime(df_copy['Date']).dt.tz_localize(None)
                datasets.append(df_copy)
        
        if not datasets:
            return pd.DataFrame()
        
        # Merge on Date
        merged = datasets[0]
        for df in datasets[1:]:
            merged = pd.merge(merged, df, on='Date', how='outer', suffixes=('', f'_{df["Source"].iloc[0]}'))
        
        return merged
    
    def clean_and_standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and standardize data using existing DataPreprocessor"""
        if not self.data_preprocessor:
            return self._simple_clean(df)
        
        try:
            # Standardize column names
            df_std = self.data_preprocessor.standardize_column_names(df)
            
            # Clean data
            df_clean = self.data_preprocessor.clean_data(df_std)
            
            # Create basic features
            df_features = self.data_preprocessor.create_basic_features(df_clean)
            
            logger.info(f"Data cleaned and standardized: {df_features.shape}")
            return df_features
        except Exception as e:
            logger.warning(f"Error using existing clean method: {e}. Using simple clean.")
            return self._simple_clean(df)
    
    def _simple_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple cleaning fallback"""
        # Handle missing values
        df_clean = df.fillna(method='ffill').fillna(method='bfill')
        
        # Remove infinite values
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        df_clean = df_clean.fillna(method='ffill').fillna(method='bfill')
        
        # Create basic features if Close column exists
        if 'Close' in df_clean.columns:
            df_clean['Returns'] = df_clean['Close'].pct_change().fillna(0)
            df_clean['Volatility'] = df_clean['Returns'].rolling(20).std().fillna(0)
            df_clean['SMA_20'] = df_clean['Close'].rolling(20).mean().fillna(df_clean['Close'])
            df_clean['SMA_50'] = df_clean['Close'].rolling(50).mean().fillna(df_clean['Close'])
        
        return df_clean
    
    def create_advanced_features(self, df: pd.DataFrame, include_sentiment: bool = True) -> pd.DataFrame:
        """Create advanced features using existing AdvancedFeatureEngineer"""
        if not self.feature_engineer:
            return self._simple_features(df)
        
        try:
            # Use existing feature engineering
            df_features = self.feature_engineer.run_complete_feature_engineering(
                df=df,
                include_technical_indicators=True,
                include_volatility_features=True,
                include_sentiment_features=include_sentiment,
                include_time_features=True,
                include_lag_features=True,
                include_market_microstructure=True
            )
            
            logger.info(f"Advanced features created: {df_features.shape}")
            return df_features
        except Exception as e:
            logger.warning(f"Error using existing feature engineering: {e}. Using simple features.")
            return self._simple_features(df)
    
    def _simple_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Simple feature creation fallback"""
        df_features = df.copy()
        
        if 'Close' in df_features.columns:
            # Technical indicators
            df_features['RSI'] = self._calculate_rsi(df_features['Close'])
            df_features['MACD'] = self._calculate_macd(df_features['Close'])
            
            # Bollinger Bands
            bb_upper, bb_lower = self._calculate_bollinger_bands(df_features['Close'])
            df_features['BB_Upper'] = bb_upper
            df_features['BB_Lower'] = bb_lower
            
            # Time features
            if 'Date' in df_features.columns:
                df_features['DayOfWeek'] = pd.to_datetime(df_features['Date']).dt.dayofweek
                df_features['Month'] = pd.to_datetime(df_features['Date']).dt.month
                df_features['Quarter'] = pd.to_datetime(df_features['Date']).dt.quarter
        
        return df_features
    
    def process_sentiment_data(self, df: pd.DataFrame, twitter_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Process sentiment data using existing SentimentPipeline"""
        if not self.sentiment_pipeline or twitter_data is None:
            return self._add_synthetic_sentiment(df)
        
        try:
            # Use existing sentiment pipeline
            sentiment_scores = self.sentiment_pipeline.process_tweets(twitter_data)
            
            # Merge sentiment scores with main data
            if 'Date' in df.columns and 'Date' in sentiment_scores.columns:
                df_with_sentiment = pd.merge(df, sentiment_scores, on='Date', how='left')
                df_with_sentiment['Sentiment_Score'] = df_with_sentiment['Sentiment_Score'].fillna(0)
                df_with_sentiment['Sentiment_Count'] = df_with_sentiment['Sentiment_Count'].fillna(0)
            else:
                df_with_sentiment = df.copy()
                df_with_sentiment['Sentiment_Score'] = 0
                df_with_sentiment['Sentiment_Count'] = 0
            
            logger.info("Sentiment data processed using existing pipeline")
            return df_with_sentiment
        except Exception as e:
            logger.warning(f"Error using existing sentiment pipeline: {e}. Using synthetic sentiment.")
            return self._add_synthetic_sentiment(df)
    
    def _add_synthetic_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add synthetic sentiment data as fallback"""
        df_sentiment = df.copy()
        
        # Generate synthetic sentiment scores
        np.random.seed(42)
        sentiment_scores = np.random.normal(0, 0.3, len(df_sentiment))
        sentiment_scores = np.clip(sentiment_scores, -1, 1)
        
        df_sentiment['Sentiment_Score'] = sentiment_scores
        df_sentiment['Sentiment_Count'] = np.random.randint(5, 20, len(df_sentiment))
        
        return df_sentiment
    
    def prepare_for_ml(self, df: pd.DataFrame, target_column: str = 'Close', 
                      sequence_length: int = 30) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Prepare data for machine learning using existing methods"""
        try:
            # Import existing dataset processor
            from dataset_lstm import StockDataProcessor
            
            # Use existing processor
            processor = StockDataProcessor(sequence_length=sequence_length)
            
            # Prepare data
            X, y, feature_names = processor.prepare_sequences(
                df, 
                target_column=target_column,
                feature_columns=[col for col in df.columns if col not in ['Date', target_column]]
            )
            
            logger.info(f"Data prepared for ML: X={X.shape}, y={y.shape}")
            return X, y, feature_names
        except Exception as e:
            logger.warning(f"Error using existing ML preparation: {e}. Using simple preparation.")
            return self._simple_ml_preparation(df, target_column, sequence_length)
    
    def _simple_ml_preparation(self, df: pd.DataFrame, target_column: str = 'Close', 
                              sequence_length: int = 30) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Simple ML preparation fallback"""
        from sklearn.preprocessing import StandardScaler
        
        # Select only numeric features
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feature_cols = [col for col in numeric_cols if col not in ['Date', target_column]]
        
        if not feature_cols:
            # Fallback to basic numeric columns if no numeric features found
            feature_cols = ['Open', 'High', 'Low', 'Volume'] if all(col in df.columns for col in ['Open', 'High', 'Low', 'Volume']) else []
        
        X_data = df[feature_cols].fillna(0).values
        y_data = df[target_column].fillna(method='ffill').values
        
        # Scale the data
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        
        X_scaled = scaler_X.fit_transform(X_data)
        y_scaled = scaler_y.fit_transform(y_data.reshape(-1, 1)).flatten()
        
        # Create sequences
        X, y = [], []
        for i in range(sequence_length, len(X_scaled)):
            X.append(X_scaled[i-sequence_length:i])
            y.append(y_scaled[i])
        
        # Store scalers for inverse transformation
        self.scaler_X = scaler_X
        self.scaler_y = scaler_y
        
        return np.array(X), np.array(y), feature_cols
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.fillna(50)
    
    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
        """Calculate MACD indicator"""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        return macd.fillna(0)
    
    def _calculate_bollinger_bands(self, prices: pd.Series, window: int = 20, num_std: float = 2) -> Tuple[pd.Series, pd.Series]:
        """Calculate Bollinger Bands"""
        rolling_mean = prices.rolling(window=window).mean()
        rolling_std = prices.rolling(window=window).std()
        upper_band = rolling_mean + (rolling_std * num_std)
        lower_band = rolling_mean - (rolling_std * num_std)
        return upper_band.fillna(prices), lower_band.fillna(prices)

def main():
    """Test the preprocessing module"""
    processor = StreamlitDataProcessor()
    
    # Create sample data
    dates = pd.date_range('2024-01-01', '2024-01-31', freq='D')
    dates = dates[dates.weekday < 5]
    
    sample_data = pd.DataFrame({
        'Date': dates,
        'Close': np.random.randn(len(dates)).cumsum() + 100,
        'Volume': np.random.randint(1000, 10000, len(dates))
    })
    
    print("Testing preprocessing module...")
    print(f"Input shape: {sample_data.shape}")
    
    # Test cleaning
    cleaned_data = processor.clean_and_standardize(sample_data)
    print(f"After cleaning: {cleaned_data.shape}")
    
    # Test feature engineering
    featured_data = processor.create_advanced_features(cleaned_data)
    print(f"After feature engineering: {featured_data.shape}")
    
    # Test ML preparation
    X, y, features = processor.prepare_for_ml(featured_data)
    print(f"ML preparation - X: {X.shape}, y: {y.shape}, features: {len(features)}")

if __name__ == "__main__":
    main()