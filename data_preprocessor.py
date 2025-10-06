"""
Data Preprocessing and Feature Engineering Module
for Hybrid Deep Learning Stock Market Forecasting Framework

This module transforms raw collected data into clean, feature-rich datasets
ready for machine learning models.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import logging
from typing import Dict, List, Optional, Tuple, Union
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.impute import SimpleImputer
import os

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_preprocessing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Comprehensive data preprocessing and feature engineering class
    """
    
    def __init__(self):
        self.scalers = {}
        self.feature_columns = []
        self.target_columns = []
        self.preprocessing_stats = {}
        
    def standardize_column_names(self, df: pd.DataFrame, data_source: str) -> pd.DataFrame:
        """
        Standardize column names across different data sources
        
        Args:
            df (DataFrame): Input dataframe
            data_source (str): Source of data ('nse', 'yfinance', 'tweets')
        
        Returns:
            DataFrame: DataFrame with standardized column names
        """
        df_clean = df.copy()
        
        # Standardize common financial columns
        column_mapping = {
            'DATE': 'Date',
            'OPEN': 'Open',
            'HIGH': 'High', 
            'LOW': 'Low',
            'CLOSE': 'Close',
            'VOLUME': 'Volume',
            'ADJUSTED CLOSE': 'Adj_Close',
            'ADJ CLOSE': 'Adj_Close',
            'ADJUSTED_CLOSE': 'Adj_Close',
            'ADJ_CLOSE': 'Adj_Close'
        }
        
        # Apply column mapping
        for old_col, new_col in column_mapping.items():
            if old_col in df_clean.columns:
                df_clean = df_clean.rename(columns={old_col: new_col})
        
        # Handle special cases for different data sources
        if data_source == 'tweets':
            # Standardize tweet-specific columns
            tweet_mapping = {
                'created_at': 'Date',
                'text': 'Tweet_Text',
                'user': 'User',
                'user_followers': 'User_Followers',
                'retweet_count': 'Retweet_Count',
                'favorite_count': 'Favorite_Count',
                'tweet_id': 'Tweet_ID'
            }
            
            for old_col, new_col in tweet_mapping.items():
                if old_col in df_clean.columns:
                    df_clean = df_clean.rename(columns={old_col: new_col})
        
        logger.info(f"Standardized column names for {data_source} data")
        return df_clean
    
    def clean_financial_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """
        Clean and validate financial data
        
        Args:
            df (DataFrame): Financial data dataframe
            symbol (str): Symbol name for logging
        
        Returns:
            DataFrame: Cleaned financial data
        """
        df_clean = df.copy()
        
        # Ensure Date column exists and is datetime
        if 'Date' not in df_clean.columns:
            logger.error(f"Date column not found in {symbol} data")
            return pd.DataFrame()
        
        # Convert Date to datetime
        df_clean['Date'] = pd.to_datetime(df_clean['Date'])
        
        # Sort by date
        df_clean = df_clean.sort_values('Date').reset_index(drop=True)
        
        # Remove duplicates
        initial_rows = len(df_clean)
        df_clean = df_clean.drop_duplicates(subset=['Date'])
        if len(df_clean) < initial_rows:
            logger.info(f"Removed {initial_rows - len(df_clean)} duplicate rows from {symbol}")
        
        # Handle missing values in OHLCV columns
        numeric_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        available_columns = [col for col in numeric_columns if col in df_clean.columns]
        
        if available_columns:
            # Forward fill missing values
            df_clean[available_columns] = df_clean[available_columns].fillna(method='ffill')
            
            # Backward fill any remaining NaNs at the beginning
            df_clean[available_columns] = df_clean[available_columns].fillna(method='bfill')
            
            # Drop rows with any remaining NaNs
            initial_rows = len(df_clean)
            df_clean = df_clean.dropna(subset=available_columns)
            if len(df_clean) < initial_rows:
                logger.info(f"Removed {initial_rows - len(df_clean)} rows with NaN values from {symbol}")
        
        # Validate data quality
        if len(df_clean) < 10:
            logger.warning(f"Insufficient data for {symbol}: only {len(df_clean)} rows")
            return pd.DataFrame()
        
        # Basic data validation
        for col in available_columns:
            if col in df_clean.columns:
                # Check for negative prices (except volume)
                if col != 'Volume':
                    if (df_clean[col] < 0).any():
                        logger.warning(f"Found negative values in {col} for {symbol}")
                        df_clean = df_clean[df_clean[col] >= 0]
                
                # Check for extreme outliers (beyond 5 standard deviations)
                mean_val = df_clean[col].mean()
                std_val = df_clean[col].std()
                outlier_mask = (df_clean[col] < mean_val - 5*std_val) | (df_clean[col] > mean_val + 5*std_val)
                if outlier_mask.any():
                    logger.warning(f"Found {outlier_mask.sum()} extreme outliers in {col} for {symbol}")
        
        logger.info(f"Cleaned {symbol} data: {len(df_clean)} rows, {len(available_columns)} columns")
        return df_clean
    
    def clean_tweet_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean and aggregate tweet data by date
        
        Args:
            df (DataFrame): Tweet data dataframe
        
        Returns:
            DataFrame: Aggregated tweet data by date
        """
        if df.empty:
            logger.warning("No tweet data to clean")
            return pd.DataFrame()
        
        df_clean = df.copy()
        
        # Ensure Date column exists and is datetime
        if 'Date' not in df_clean.columns:
            logger.error("Date column not found in tweet data")
            return pd.DataFrame()
        
        # Convert Date to datetime
        df_clean['Date'] = pd.to_datetime(df_clean['Date'])
        
        # Aggregate tweets by date
        tweet_aggregated = df_clean.groupby(df_clean['Date'].dt.date).agg({
            'Tweet_Text': 'count',  # Tweet count per day
            'User_Followers': 'mean',  # Average followers per day
            'Retweet_Count': 'sum',  # Total retweets per day
            'Favorite_Count': 'sum',  # Total favorites per day
            'Tweet_ID': 'nunique'  # Unique users per day
        }).reset_index()
        
        # Rename columns
        tweet_aggregated.columns = [
            'Date', 'Tweet_Count', 'Avg_User_Followers', 
            'Total_Retweets', 'Total_Favorites', 'Unique_Users'
        ]
        
        # Convert Date back to datetime
        tweet_aggregated['Date'] = pd.to_datetime(tweet_aggregated['Date'])
        
        # Add derived features
        tweet_aggregated['Tweet_Engagement'] = (
            tweet_aggregated['Total_Retweets'] + tweet_aggregated['Total_Favorites']
        )
        tweet_aggregated['Avg_Engagement_Per_Tweet'] = (
            tweet_aggregated['Tweet_Engagement'] / tweet_aggregated['Tweet_Count']
        ).fillna(0)
        
        # Sort by date
        tweet_aggregated = tweet_aggregated.sort_values('Date').reset_index(drop=True)
        
        logger.info(f"Aggregated tweet data: {len(tweet_aggregated)} days")
        return tweet_aggregated
    
    def merge_financial_data(self, nse_data: Dict, yfinance_data: Dict) -> pd.DataFrame:
        """
        Merge NSE and yFinance data on common dates
        
        Args:
            nse_data (dict): NSE data dictionary
            yfinance_data (dict): yFinance data dictionary
        
        Returns:
            DataFrame: Merged financial data
        """
        all_financial_data = []
        
        # Process NSE data
        for symbol, df in nse_data.items():
            if not df.empty:
                df_clean = self.clean_financial_data(df, symbol)
                if not df_clean.empty:
                    # Add source identifier
                    df_clean['Source'] = 'NSE'
                    df_clean['Symbol'] = symbol
                    all_financial_data.append(df_clean)
        
        # Process yFinance data
        for symbol, df in yfinance_data.items():
            if not df.empty:
                df_clean = self.clean_financial_data(df, symbol)
                if not df_clean.empty:
                    # Add source identifier
                    df_clean['Source'] = 'YFINANCE'
                    df_clean['Symbol'] = symbol
                    all_financial_data.append(df_clean)
        
        if not all_financial_data:
            logger.error("No financial data to merge")
            return pd.DataFrame()
        
        # Combine all financial data
        combined_financial = pd.concat(all_financial_data, ignore_index=True)
        
        # Create a wide format with symbols as columns
        wide_data = []
        
        for source in ['NSE', 'YFINANCE']:
            source_data = combined_financial[combined_financial['Source'] == source]
            if not source_data.empty:
                for symbol in source_data['Symbol'].unique():
                    symbol_data = source_data[source_data['Symbol'] == symbol].copy()
                    
                    # Rename columns to include symbol
                    rename_cols = {
                        'Open': f'{symbol}_Open',
                        'High': f'{symbol}_High',
                        'Low': f'{symbol}_Low',
                        'Close': f'{symbol}_Close',
                        'Volume': f'{symbol}_Volume'
                    }
                    
                    # Only rename columns that exist
                    existing_cols = {k: v for k, v in rename_cols.items() if k in symbol_data.columns}
                    symbol_data = symbol_data.rename(columns=existing_cols)
                    
                    # Select only Date and renamed columns
                    select_cols = ['Date'] + list(existing_cols.values())
                    symbol_data = symbol_data[select_cols]
                    
                    wide_data.append(symbol_data)
        
        if not wide_data:
            logger.error("No data to merge")
            return pd.DataFrame()
        
        # Merge all symbols on Date
        merged_data = wide_data[0]
        for df in wide_data[1:]:
            merged_data = merged_data.merge(df, on='Date', how='outer')
        
        # Sort by date and fill missing values
        merged_data = merged_data.sort_values('Date').reset_index(drop=True)
        
        # Forward fill missing values
        numeric_cols = merged_data.select_dtypes(include=[np.number]).columns
        merged_data[numeric_cols] = merged_data[numeric_cols].fillna(method='ffill')
        
        # Drop rows with any remaining NaNs
        initial_rows = len(merged_data)
        merged_data = merged_data.dropna()
        if len(merged_data) < initial_rows:
            logger.info(f"Removed {initial_rows - len(merged_data)} rows with missing values after merge")
        
        logger.info(f"Merged financial data: {len(merged_data)} rows, {len(merged_data.columns)} columns")
        return merged_data
    
    def add_technical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators and features to the dataset
        
        Args:
            df (DataFrame): Financial data dataframe
        
        Returns:
            DataFrame: Dataframe with technical features
        """
        df_features = df.copy()
        
        # Get all Close price columns
        close_cols = [col for col in df_features.columns if col.endswith('_Close')]
        
        for close_col in close_cols:
            symbol = close_col.replace('_Close', '')
            
            # Daily returns
            df_features[f'{symbol}_Return'] = df_features[close_col].pct_change()
            df_features[f'{symbol}_Log_Return'] = np.log(df_features[close_col] / df_features[close_col].shift(1))
            
            # Lag features (1, 3, 5 days)
            for lag in [1, 3, 5]:
                df_features[f'{symbol}_Close_Lag_{lag}'] = df_features[close_col].shift(lag)
                df_features[f'{symbol}_Return_Lag_{lag}'] = df_features[f'{symbol}_Return'].shift(lag)
            
            # Rolling statistics (7-day, 14-day)
            for window in [7, 14]:
                df_features[f'{symbol}_SMA_{window}'] = df_features[close_col].rolling(window=window).mean()
                df_features[f'{symbol}_STD_{window}'] = df_features[close_col].rolling(window=window).std()
                df_features[f'{symbol}_Min_{window}'] = df_features[close_col].rolling(window=window).min()
                df_features[f'{symbol}_Max_{window}'] = df_features[close_col].rolling(window=window).max()
            
            # Volatility (rolling standard deviation of returns)
            df_features[f'{symbol}_Volatility_20'] = df_features[f'{symbol}_Return'].rolling(window=20).std()
            
            # Price momentum
            df_features[f'{symbol}_Momentum_5'] = df_features[close_col] / df_features[close_col].shift(5) - 1
            df_features[f'{symbol}_Momentum_10'] = df_features[close_col] / df_features[close_col].shift(10) - 1
            
            # Volume features (if available)
            volume_col = f'{symbol}_Volume'
            if volume_col in df_features.columns:
                df_features[f'{symbol}_Volume_MA_5'] = df_features[volume_col].rolling(window=5).mean()
                df_features[f'{symbol}_Volume_MA_20'] = df_features[volume_col].rolling(window=20).mean()
                df_features[f'{symbol}_Volume_Ratio'] = df_features[volume_col] / df_features[f'{symbol}_Volume_MA_20']
        
        # Add market-wide features
        if len(close_cols) > 1:
            # Market correlation features
            close_data = df_features[close_cols]
            for i, col1 in enumerate(close_cols):
                for j, col2 in enumerate(close_cols[i+1:], i+1):
                    symbol1 = col1.replace('_Close', '')
                    symbol2 = col2.replace('_Close', '')
                    df_features[f'{symbol1}_{symbol2}_Corr_20'] = (
                        close_data[col1].rolling(20).corr(close_data[col2])
                    )
        
        # Drop rows with NaN values from rolling calculations
        initial_rows = len(df_features)
        df_features = df_features.dropna()
        if len(df_features) < initial_rows:
            logger.info(f"Removed {initial_rows - len(df_features)} rows with NaN values after feature engineering")
        
        logger.info(f"Added technical features: {len(df_features)} rows, {len(df_features.columns)} columns")
        return df_features
    
    def normalize_features(self, df: pd.DataFrame, method: str = 'minmax') -> pd.DataFrame:
        """
        Normalize numerical features
        
        Args:
            df (DataFrame): Input dataframe
            method (str): Normalization method ('minmax', 'standard', 'robust')
        
        Returns:
            DataFrame: Dataframe with normalized features
        """
        df_normalized = df.copy()
        
        # Separate Date column and non-numeric columns
        date_col = 'Date'
        non_numeric_cols = df_normalized.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Get numeric columns for normalization
        numeric_cols = df_normalized.select_dtypes(include=[np.number]).columns.tolist()
        
        if not numeric_cols:
            logger.warning("No numeric columns to normalize")
            return df_normalized
        
        # Create scaler
        if method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'standard':
            scaler = StandardScaler()
        elif method == 'robust':
            from sklearn.preprocessing import RobustScaler
            scaler = RobustScaler()
        else:
            logger.error(f"Unknown normalization method: {method}")
            return df_normalized
        
        # Fit and transform numeric columns
        df_normalized[numeric_cols] = scaler.fit_transform(df_normalized[numeric_cols])
        
        # Store scaler for later use
        self.scalers[method] = scaler
        
        logger.info(f"Normalized {len(numeric_cols)} columns using {method} scaling")
        return df_normalized
    
    def create_final_dataset(self, financial_data: pd.DataFrame, tweet_data: pd.DataFrame = None) -> pd.DataFrame:
        """
        Create the final dataset by merging financial and tweet data
        
        Args:
            financial_data (DataFrame): Processed financial data
            tweet_data (DataFrame): Processed tweet data (optional)
        
        Returns:
            DataFrame: Final merged dataset ready for modeling
        """
        final_data = financial_data.copy()
        
        # Merge tweet data if available
        if tweet_data is not None and not tweet_data.empty:
            # Ensure Date columns are compatible
            final_data['Date'] = pd.to_datetime(final_data['Date'])
            tweet_data['Date'] = pd.to_datetime(tweet_data['Date'])
            
            # Merge on Date
            initial_rows = len(final_data)
            final_data = final_data.merge(tweet_data, on='Date', how='left')
            
            # Fill missing tweet features with 0
            tweet_cols = [col for col in tweet_data.columns if col != 'Date']
            final_data[tweet_cols] = final_data[tweet_cols].fillna(0)
            
            logger.info(f"Merged tweet data: {len(final_data)} rows (was {initial_rows})")
        else:
            # Add placeholder tweet features
            tweet_features = ['Tweet_Count', 'Avg_User_Followers', 'Total_Retweets', 
                            'Total_Favorites', 'Unique_Users', 'Tweet_Engagement', 
                            'Avg_Engagement_Per_Tweet']
            
            for feature in tweet_features:
                final_data[feature] = 0
            
            logger.info("Added placeholder tweet features")
        
        # Ensure Date is the index
        final_data = final_data.set_index('Date')
        
        # Sort by date
        final_data = final_data.sort_index()
        
        # Store feature information
        self.feature_columns = [col for col in final_data.columns if col not in ['Date']]
        
        # Store target columns (Close prices)
        self.target_columns = [col for col in final_data.columns if col.endswith('_Close')]
        
        # Generate preprocessing statistics
        self.preprocessing_stats = {
            'total_rows': len(final_data),
            'total_features': len(self.feature_columns),
            'target_columns': self.target_columns,
            'date_range': {
                'start': final_data.index.min().strftime('%Y-%m-%d'),
                'end': final_data.index.max().strftime('%Y-%m-%d')
            },
            'missing_values': final_data.isnull().sum().sum(),
            'duplicate_rows': final_data.index.duplicated().sum()
        }
        
        logger.info(f"Final dataset created: {len(final_data)} rows, {len(self.feature_columns)} features")
        return final_data
    
    def run_complete_preprocessing(self, collected_data: Dict, 
                                 normalize: bool = True, 
                                 normalization_method: str = 'minmax',
                                 save_to_file: bool = True,
                                 output_dir: str = 'preprocessed_data') -> pd.DataFrame:
        """
        Run the complete preprocessing pipeline
        
        Args:
            collected_data (dict): Data from collection pipeline
            normalize (bool): Whether to normalize features
            normalization_method (str): Normalization method
            save_to_file (bool): Whether to save processed data
            output_dir (str): Output directory
        
        Returns:
            DataFrame: Final preprocessed dataset
        """
        logger.info("Starting complete data preprocessing pipeline...")
        
        # Extract data
        nse_data = collected_data.get('nse_data', {})
        yfinance_data = collected_data.get('yfinance_data', {})
        tweets_data = collected_data.get('tweets_data', pd.DataFrame())
        
        # Step 1: Clean and merge financial data
        logger.info("Step 1: Cleaning and merging financial data...")
        financial_data = self.merge_financial_data(nse_data, yfinance_data)
        
        if financial_data.empty:
            logger.error("No financial data available for preprocessing")
            return pd.DataFrame()
        
        # Step 2: Clean tweet data
        logger.info("Step 2: Cleaning and aggregating tweet data...")
        if not tweets_data.empty:
            tweet_data = self.clean_tweet_data(tweets_data)
        else:
            tweet_data = pd.DataFrame()
        
        # Step 3: Add technical features
        logger.info("Step 3: Adding technical features...")
        financial_data = self.add_technical_features(financial_data)
        
        # Step 4: Create final dataset
        logger.info("Step 4: Creating final dataset...")
        final_dataset = self.create_final_dataset(financial_data, tweet_data)
        
        # Step 5: Normalize features if requested
        if normalize:
            logger.info(f"Step 5: Normalizing features using {normalization_method}...")
            final_dataset = self.normalize_features(final_dataset, normalization_method)
        
        # Step 6: Save to file if requested
        if save_to_file:
            logger.info("Step 6: Saving preprocessed data...")
            os.makedirs(output_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"preprocessed_dataset_{timestamp}.csv"
            filepath = os.path.join(output_dir, filename)
            
            final_dataset.to_csv(filepath)
            logger.info(f"Saved preprocessed data to: {filepath}")
            
            # Save preprocessing statistics
            stats_file = os.path.join(output_dir, f"preprocessing_stats_{timestamp}.json")
            import json
            with open(stats_file, 'w') as f:
                json.dump(self.preprocessing_stats, f, indent=2, default=str)
            logger.info(f"Saved preprocessing statistics to: {stats_file}")
        
        logger.info("Data preprocessing pipeline completed successfully!")
        return final_dataset


def main():
    """
    Main function to demonstrate the preprocessing pipeline
    """
    # Example usage
    preprocessor = DataPreprocessor()
    
    # Load sample data (you would use actual collected data here)
    print("Data Preprocessing Pipeline Demo")
    print("=" * 50)
    
    # Create sample data structure
    sample_data = {
        'nse_data': {},
        'yfinance_data': {},
        'tweets_data': pd.DataFrame()
    }
    
    print("Note: This is a demo. In practice, you would pass the actual collected data.")
    print("To use this module:")
    print("1. Run your data collection pipeline")
    print("2. Pass the collected data to preprocessor.run_complete_preprocessing()")
    print("3. Get a clean, feature-rich dataset ready for modeling")


if __name__ == "__main__":
    main()
