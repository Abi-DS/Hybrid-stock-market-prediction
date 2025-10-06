"""
Advanced Feature Engineering Module
for Hybrid Deep Learning Stock Market Forecasting Framework

This module provides advanced feature engineering capabilities including:
- Advanced technical indicators
- Market microstructure features
- Sentiment-based features
- Time-based features
- Statistical features
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import logging
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.signal import savgol_filter
# Try to import TA-Lib, but make it optional
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    TALIB_AVAILABLE = False
    print("Warning: TA-Lib not available. Advanced technical indicators will be skipped.")
    print("Install with: pip install TA-Lib-binary (Windows) or conda install -c conda-forge ta-lib")

import warnings

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('feature_engineering.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class AdvancedFeatureEngineer:
    """
    Advanced feature engineering class with specialized financial indicators
    """
    
    def __init__(self):
        self.feature_groups = {}
        self.feature_importance = {}
        
    def add_advanced_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add advanced technical indicators using TA-Lib
        
        Args:
            df (DataFrame): Financial data with OHLCV columns
        
        Returns:
            DataFrame: Dataframe with advanced technical indicators
        """
        if not TALIB_AVAILABLE:
            logger.warning("TA-Lib not available. Skipping advanced technical indicators.")
            return df
        
        df_features = df.copy()
        
        # Get all OHLCV columns for each symbol
        symbols = set()
        for col in df_features.columns:
            if '_Close' in col:
                symbol = col.replace('_Close', '')
                symbols.add(symbol)
        
        for symbol in symbols:
            # Check if we have all required OHLCV data
            ohlcv_cols = {
                'open': f'{symbol}_Open',
                'high': f'{symbol}_High', 
                'low': f'{symbol}_Low',
                'close': f'{symbol}_Close',
                'volume': f'{symbol}_Volume'
            }
            
            # Only proceed if we have at least OHLC data
            if all(col in df_features.columns for col in [ohlcv_cols['open'], ohlcv_cols['high'], 
                                                        ohlcv_cols['low'], ohlcv_cols['close']]):
                
                try:
                    # Extract OHLC data
                    open_data = df_features[ohlcv_cols['open']].values
                    high_data = df_features[ohlcv_cols['high']].values
                    low_data = df_features[ohlcv_cols['low']].values
                    close_data = df_features[ohlcv_cols['close']].values
                    volume_data = df_features[ohlcv_cols['volume']].values if ohlcv_cols['volume'] in df_features.columns else None
                    
                    # Trend Indicators
                    # ADX (Average Directional Index)
                    df_features[f'{symbol}_ADX'] = talib.ADX(high_data, low_data, close_data, timeperiod=14)
                    
                    # AROON
                    df_features[f'{symbol}_AROON_UP'], df_features[f'{symbol}_AROON_DOWN'] = talib.AROON(high_data, low_data, timeperiod=14)
                    df_features[f'{symbol}_AROON_OSC'] = talib.AROONOSC(high_data, low_data, timeperiod=14)
                    
                    # CCI (Commodity Channel Index)
                    df_features[f'{symbol}_CCI'] = talib.CCI(high_data, low_data, close_data, timeperiod=14)
                    
                    # Momentum Indicators
                    # Williams %R
                    df_features[f'{symbol}_WILLR'] = talib.WILLR(high_data, low_data, close_data, timeperiod=14)
                    
                    # Stochastic
                    df_features[f'{symbol}_STOCH_K'], df_features[f'{symbol}_STOCH_D'] = talib.STOCH(high_data, low_data, close_data)
                    
                    # ROC (Rate of Change)
                    df_features[f'{symbol}_ROC'] = talib.ROC(close_data, timeperiod=10)
                    
                    # MOM (Momentum)
                    df_features[f'{symbol}_MOM'] = talib.MOM(close_data, timeperiod=10)
                    
                    # Volatility Indicators
                    # ATR (Average True Range)
                    df_features[f'{symbol}_ATR'] = talib.ATR(high_data, low_data, close_data, timeperiod=14)
                    
                    # NATR (Normalized Average True Range)
                    df_features[f'{symbol}_NATR'] = talib.NATR(high_data, low_data, close_data, timeperiod=14)
                    
                    # TRANGE (True Range)
                    df_features[f'{symbol}_TRANGE'] = talib.TRANGE(high_data, low_data, close_data)
                    
                    # Volume Indicators (if volume data available)
                    if volume_data is not None:
                        # OBV (On Balance Volume)
                        df_features[f'{symbol}_OBV'] = talib.OBV(close_data, volume_data)
                        
                        # AD (Accumulation/Distribution Line)
                        df_features[f'{symbol}_AD'] = talib.AD(high_data, low_data, close_data, volume_data)
                        
                        # ADOSC (Chaikin A/D Oscillator)
                        df_features[f'{symbol}_ADOSC'] = talib.ADOSC(high_data, low_data, close_data, volume_data)
                        
                        # MFI (Money Flow Index)
                        df_features[f'{symbol}_MFI'] = talib.MFI(high_data, low_data, close_data, volume_data, timeperiod=14)
                    
                    # Price Pattern Recognition
                    # Doji
                    df_features[f'{symbol}_DOJI'] = talib.CDLDOJI(open_data, high_data, low_data, close_data)
                    
                    # Hammer
                    df_features[f'{symbol}_HAMMER'] = talib.CDLHAMMER(open_data, high_data, low_data, close_data)
                    
                    # Engulfing
                    df_features[f'{symbol}_ENGULFING'] = talib.CDLENGULFING(open_data, high_data, low_data, close_data)
                    
                    # Morning Star
                    df_features[f'{symbol}_MORNINGSTAR'] = talib.CDLMORNINGSTAR(open_data, high_data, low_data, close_data)
                    
                    # Evening Star
                    df_features[f'{symbol}_EVENINGSTAR'] = talib.CDLEVENINGSTAR(open_data, high_data, low_data, close_data)
                    
                    logger.info(f"Added advanced technical indicators for {symbol}")
                    
                except Exception as e:
                    logger.warning(f"Error adding advanced indicators for {symbol}: {str(e)}")
                    continue
        
        return df_features
    
    def add_market_microstructure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add market microstructure features
        
        Args:
            df (DataFrame): Financial data dataframe
        
        Returns:
            DataFrame: Dataframe with microstructure features
        """
        df_features = df.copy()
        
        # Get all Close price columns
        close_cols = [col for col in df_features.columns if col.endswith('_Close')]
        
        for close_col in close_cols:
            symbol = close_col.replace('_Close', '')
            
            # High-Low Spread
            high_col = f'{symbol}_High'
            low_col = f'{symbol}_Low'
            
            if high_col in df_features.columns and low_col in df_features.columns:
                df_features[f'{symbol}_HL_Spread'] = (
                    df_features[high_col] - df_features[low_col]
                ) / df_features[close_col]
                
                # Normalized High-Low Spread
                df_features[f'{symbol}_HL_Spread_Norm'] = (
                    df_features[f'{symbol}_HL_Spread'] / df_features[f'{symbol}_HL_Spread'].rolling(20).mean()
                )
            
            # Price Efficiency Ratio (PER)
            returns = df_features[f'{symbol}_Return'] if f'{symbol}_Return' in df_features.columns else df_features[close_col].pct_change()
            
            if not returns.isna().all():
                # Calculate PER as ratio of actual to random walk variance
                actual_variance = returns.rolling(20).var()
                random_walk_variance = returns.rolling(20).apply(lambda x: np.var(np.diff(x)))
                df_features[f'{symbol}_PER'] = actual_variance / (random_walk_variance + 1e-8)
            
            # Volume-Price Trend (VPT)
            volume_col = f'{symbol}_Volume'
            if volume_col in df_features.columns:
                # Calculate VPT more safely
                price_change = df_features[close_col].pct_change()
                # Replace inf values with 0
                price_change = price_change.replace([np.inf, -np.inf], 0)
                vpt = (price_change * df_features[volume_col]).cumsum()
                df_features[f'{symbol}_VPT'] = vpt
                
                # VPT moving average
                df_features[f'{symbol}_VPT_MA'] = vpt.rolling(20).mean()
            
            # Price Velocity and Acceleration
            df_features[f'{symbol}_Price_Velocity'] = df_features[close_col].diff()
            df_features[f'{symbol}_Price_Acceleration'] = df_features[f'{symbol}_Price_Velocity'].diff()
            
            # Price Momentum Divergence
            price_momentum = df_features[close_col] / df_features[close_col].shift(5)
            volume_momentum = df_features[volume_col] / df_features[volume_col].rolling(5).mean() if volume_col in df_features.columns else 1
            
            df_features[f'{symbol}_Momentum_Divergence'] = price_momentum - volume_momentum
        
        logger.info("Added market microstructure features")
        return df_features
    
    def add_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add statistical features
        
        Args:
            df (DataFrame): Financial data dataframe
        
        Returns:
            DataFrame: Dataframe with statistical features
        """
        df_features = df.copy()
        
        # Get all Close price columns
        close_cols = [col for col in df_features.columns if col.endswith('_Close')]
        
        for close_col in close_cols:
            symbol = close_col.replace('_Close', '')
            
            # Z-Score of price
            df_features[f'{symbol}_Price_ZScore'] = (
                (df_features[close_col] - df_features[close_col].rolling(20).mean()) / 
                df_features[close_col].rolling(20).std()
            )
            
            # Price percentile rank
            df_features[f'{symbol}_Price_Percentile'] = df_features[close_col].rolling(20).rank(pct=True)
            
            # Skewness and Kurtosis
            df_features[f'{symbol}_Price_Skewness'] = df_features[close_col].rolling(20).skew()
            df_features[f'{symbol}_Price_Kurtosis'] = df_features[close_col].rolling(20).kurt()
            
            # Quantile-based features
            q25_col = f'{symbol}_Price_Q25'
            q75_col = f'{symbol}_Price_Q75'
            
            df_features[q25_col] = df_features[close_col].rolling(20).quantile(0.25)
            df_features[q75_col] = df_features[close_col].rolling(20).quantile(0.75)
            
            # Interquartile Range
            df_features[f'{symbol}_Price_IQR'] = (
                df_features[q75_col] - df_features[q25_col]
            )
            
            # Coefficient of Variation
            df_features[f'{symbol}_Price_CV'] = (
                df_features[close_col].rolling(20).std() / df_features[close_col].rolling(20).mean()
            )
            
            # Hurst Exponent (simplified)
            def hurst_exponent(ts, max_lag=20):
                try:
                    if len(ts) < max_lag:
                        return np.nan
                    lags = range(2, max_lag)
                    tau = [np.sqrt(np.std(np.subtract(ts[lag:], ts[:-lag]))) for lag in lags]
                    if len(tau) < 2:
                        return np.nan
                    reg = np.polyfit(np.log(lags), np.log(tau), 1)
                    return reg[0]
                except:
                    return np.nan
            
            df_features[f'{symbol}_Hurst_Exponent'] = df_features[close_col].rolling(50).apply(
                lambda x: hurst_exponent(x.values) if len(x) >= 50 else np.nan
            )
        
        logger.info("Added statistical features")
        return df_features
    
    def add_time_based_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add time-based features
        
        Args:
            df (DataFrame): Financial data dataframe
        
        Returns:
            DataFrame: Dataframe with time-based features
        """
        df_features = df.copy()
        
        # Ensure we have a datetime index
        if not isinstance(df_features.index, pd.DatetimeIndex):
            if 'Date' in df_features.columns:
                df_features = df_features.set_index('Date')
            else:
                logger.warning("No Date column found for time-based features")
                return df_features
        
        # Day of week (0=Monday, 6=Sunday)
        df_features['DayOfWeek'] = df_features.index.dayofweek
        
        # Day of month
        df_features['DayOfMonth'] = df_features.index.day
        
        # Month
        df_features['Month'] = df_features.index.month
        
        # Quarter
        df_features['Quarter'] = df_features.index.quarter
        
        # Year
        df_features['Year'] = df_features.index.year
        
        # Week of year
        df_features['WeekOfYear'] = df_features.index.isocalendar().week
        
        # Is month end/start
        df_features['IsMonthEnd'] = df_features.index.is_month_end.astype(int)
        df_features['IsMonthStart'] = df_features.index.is_month_start.astype(int)
        
        # Is quarter end/start
        df_features['IsQuarterEnd'] = df_features.index.is_quarter_end.astype(int)
        df_features['IsQuarterStart'] = df_features.index.is_quarter_start.astype(int)
        
        # Is year end/start
        df_features['IsYearEnd'] = df_features.index.is_year_end.astype(int)
        df_features['IsYearStart'] = df_features.index.is_year_start.astype(int)
        
        # Days since start of data
        df_features['DaysSinceStart'] = (df_features.index - df_features.index.min()).days
        
        # Days to next month end
        df_features['DaysToMonthEnd'] = (
            df_features.index.to_period('M').to_timestamp() + pd.offsets.MonthEnd(1) - df_features.index
        ).days
        
        # Seasonal features (using sine/cosine for cyclical encoding)
        df_features['Month_Sin'] = np.sin(2 * np.pi * df_features['Month'] / 12)
        df_features['Month_Cos'] = np.cos(2 * np.pi * df_features['Month'] / 12)
        df_features['DayOfWeek_Sin'] = np.sin(2 * np.pi * df_features['DayOfWeek'] / 7)
        df_features['DayOfWeek_Cos'] = np.cos(2 * np.pi * df_features['DayOfWeek'] / 7)
        
        # Market session indicators (assuming Indian market hours)
        df_features['IsMarketOpen'] = 1  # Placeholder - you can customize based on market hours
        
        logger.info("Added time-based features")
        return df_features
    
    def add_sentiment_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add sentiment-based features from tweet data
        
        Args:
            df (DataFrame): Dataframe with tweet features
        
        Returns:
            DataFrame: Dataframe with enhanced sentiment features
        """
        df_features = df.copy()
        
        # Check if tweet features exist
        tweet_cols = [col for col in df_features.columns if 'Tweet' in col or 'User' in col or 'Engagement' in col]
        
        if not tweet_cols:
            logger.info("No tweet features found, adding placeholder sentiment features")
            # Add placeholder sentiment features
            sentiment_features = [
                'Sentiment_Score', 'Sentiment_Compound', 'Sentiment_Positive', 
                'Sentiment_Negative', 'Sentiment_Neutral', 'Fear_Greed_Index',
                'Market_Sentiment', 'News_Sentiment', 'Social_Sentiment'
            ]
            
            for feature in sentiment_features:
                df_features[feature] = 0
        else:
            logger.info(f"Found {len(tweet_cols)} tweet features, enhancing sentiment analysis")
            
            # Enhanced engagement metrics
            if 'Tweet_Count' in df_features.columns:
                # Tweet volume momentum
                df_features['Tweet_Volume_Momentum'] = (
                    df_features['Tweet_Count'] / df_features['Tweet_Count'].rolling(7).mean()
                )
                
                # Tweet volume volatility
                df_features['Tweet_Volume_Volatility'] = df_features['Tweet_Count'].rolling(7).std()
            
            if 'Tweet_Engagement' in df_features.columns:
                # Engagement momentum
                df_features['Engagement_Momentum'] = (
                    df_features['Tweet_Engagement'] / df_features['Tweet_Engagement'].rolling(7).mean()
                )
                
                # Engagement efficiency (engagement per tweet)
                if 'Tweet_Count' in df_features.columns:
                    df_features['Engagement_Efficiency'] = (
                        df_features['Tweet_Engagement'] / (df_features['Tweet_Count'] + 1)
                    )
            
            # Sentiment indicators (placeholder - would be filled by actual sentiment analysis)
            df_features['Sentiment_Score'] = 0  # -1 to 1 scale
            df_features['Sentiment_Compound'] = 0  # VADER compound score
            df_features['Sentiment_Positive'] = 0  # Positive sentiment ratio
            df_features['Sentiment_Negative'] = 0  # Negative sentiment ratio
            df_features['Sentiment_Neutral'] = 0  # Neutral sentiment ratio
            
            # Market sentiment indicators
            df_features['Fear_Greed_Index'] = 50  # 0-100 scale
            df_features['Market_Sentiment'] = 0  # -1 to 1 scale
            df_features['News_Sentiment'] = 0  # -1 to 1 scale
            df_features['Social_Sentiment'] = 0  # -1 to 1 scale
            
            # Sentiment momentum
            df_features['Sentiment_Momentum'] = df_features['Sentiment_Score'].rolling(7).mean()
            df_features['Sentiment_Volatility'] = df_features['Sentiment_Score'].rolling(7).std()
        
        logger.info("Added sentiment features")
        return df_features
    
    def add_cross_asset_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add cross-asset correlation and relative strength features
        
        Args:
            df (DataFrame): Financial data dataframe
        
        Returns:
            DataFrame: Dataframe with cross-asset features
        """
        df_features = df.copy()
        
        # Get all Close price columns
        close_cols = [col for col in df_features.columns if col.endswith('_Close')]
        
        if len(close_cols) < 2:
            logger.info("Insufficient symbols for cross-asset features")
            return df_features
        
        # Calculate relative strength for each symbol
        for close_col in close_cols:
            symbol = close_col.replace('_Close', '')
            
            # Relative strength vs market (assuming first symbol is market index)
            market_col = close_cols[0]
            if close_col != market_col:
                market_symbol = market_col.replace('_Close', '')
                # Avoid division by zero
                market_prices = df_features[market_col].replace(0, np.nan)
                df_features[f'{symbol}_vs_{market_symbol}_RS'] = (
                    df_features[close_col] / market_prices
                )
                
                # Relative strength momentum
                rs_col = f'{symbol}_vs_{market_symbol}_RS'
                rs_shifted = df_features[rs_col].shift(5).replace(0, np.nan)
                df_features[f'{symbol}_vs_{market_symbol}_RS_Momentum'] = (
                    df_features[rs_col] / rs_shifted
                )
        
        # Cross-asset correlations
        close_data = df_features[close_cols]
        
        for i, col1 in enumerate(close_cols):
            for j, col2 in enumerate(close_cols[i+1:], i+1):
                symbol1 = col1.replace('_Close', '')
                symbol2 = col2.replace('_Close', '')
                
                # Rolling correlation
                df_features[f'{symbol1}_{symbol2}_Corr_20'] = (
                    close_data[col1].rolling(20).corr(close_data[col2])
                )
                
                # Rolling beta
                returns1 = df_features[f'{symbol1}_Return'] if f'{symbol1}_Return' in df_features.columns else close_data[col1].pct_change()
                returns2 = df_features[f'{symbol2}_Return'] if f'{symbol2}_Return' in df_features.columns else close_data[col2].pct_change()
                
                if not returns1.isna().all() and not returns2.isna().all():
                    # Calculate rolling beta
                    def rolling_beta(x, y):
                        if len(x) < 20:
                            return np.nan
                        try:
                            return np.cov(x, y)[0, 1] / np.var(y)
                        except:
                            return np.nan
                    
                    # Calculate rolling beta more safely
                    def safe_rolling_beta(x):
                        if len(x) < 20:
                            return np.nan
                        try:
                            # Get corresponding returns2 values for the same period
                            start_idx = x.index[0]
                            end_idx = x.index[-1]
                            y_values = returns2.loc[start_idx:end_idx].values
                            if len(y_values) == len(x):
                                return np.cov(x, y_values)[0, 1] / np.var(y_values)
                            else:
                                return np.nan
                        except:
                            return np.nan
                    
                    df_features[f'{symbol1}_{symbol2}_Beta_20'] = returns1.rolling(20).apply(safe_rolling_beta)
        
        # Market breadth indicators
        if len(close_cols) > 5:  # Only if we have enough symbols
            # Calculate percentage of symbols above their moving averages
            for ma_period in [20, 50]:
                above_ma_count = pd.DataFrame()
                for close_col in close_cols:
                    symbol = close_col.replace('_Close', '')
                    ma_col = f'{symbol}_SMA_{ma_period}' if f'{symbol}_SMA_{ma_period}' in df_features.columns else close_col.rolling(ma_period).mean()
                    above_ma_count[symbol] = (df_features[close_col] > ma_col).astype(int)
                
                df_features[f'Market_Breadth_{ma_period}'] = above_ma_count.sum(axis=1) / max(len(close_cols), 1)
        
        logger.info("Added cross-asset features")
        return df_features
    
    def run_complete_feature_engineering(self, df: pd.DataFrame, 
                                       include_advanced_indicators: bool = True,
                                       include_microstructure: bool = True,
                                       include_statistical: bool = True,
                                       include_time_based: bool = True,
                                       include_sentiment: bool = True,
                                       include_cross_asset: bool = True) -> pd.DataFrame:
        """
        Run the complete feature engineering pipeline
        
        Args:
            df (DataFrame): Input dataframe
            include_* (bool): Flags to control which feature groups to include
        
        Returns:
            DataFrame: Dataframe with all engineered features
        """
        logger.info("Starting complete feature engineering pipeline...")
        
        df_features = df.copy()
        
        # Step 1: Advanced Technical Indicators
        if include_advanced_indicators:
            logger.info("Step 1: Adding advanced technical indicators...")
            df_features = self.add_advanced_technical_indicators(df_features)
        
        # Step 2: Market Microstructure Features
        if include_microstructure:
            logger.info("Step 2: Adding market microstructure features...")
            df_features = self.add_market_microstructure_features(df_features)
        
        # Step 3: Statistical Features
        if include_statistical:
            logger.info("Step 3: Adding statistical features...")
            df_features = self.add_statistical_features(df_features)
        
        # Step 4: Time-based Features
        if include_time_based:
            logger.info("Step 4: Adding time-based features...")
            df_features = self.add_time_based_features(df_features)
        
        # Step 5: Sentiment Features
        if include_sentiment:
            logger.info("Step 5: Adding sentiment features...")
            df_features = self.add_sentiment_features(df_features)
        
        # Step 6: Cross-asset Features
        if include_cross_asset:
            logger.info("Step 6: Adding cross-asset features...")
            df_features = self.add_cross_asset_features(df_features)
        
        # Final cleanup
        logger.info("Final cleanup and validation...")
        
        # Remove infinite values
        df_features = df_features.replace([np.inf, -np.inf], np.nan)
        
        # Log NaN statistics before cleanup
        nan_counts = df_features.isnull().sum()
        total_nans = nan_counts.sum()
        logger.info(f"Total NaN values before cleanup: {total_nans}")
        
        if total_nans > 0:
            # Show columns with most NaNs
            nan_counts_sorted = nan_counts[nan_counts > 0].sort_values(ascending=False)
            logger.info(f"Columns with most NaNs: {nan_counts_sorted.head(10).to_dict()}")
            
            # Remove columns that are mostly NaN (>50% NaN values)
            high_nan_cols = nan_counts[nan_counts > len(df_features) * 0.5].index.tolist()
            if high_nan_cols:
                logger.warning(f"Removing {len(high_nan_cols)} columns with >50% NaN values: {high_nan_cols}")
                df_features = df_features.drop(columns=high_nan_cols)
        
        # Forward fill remaining NaNs
        df_features = df_features.fillna(method='ffill')
        
        # Backward fill any remaining NaNs at the beginning
        df_features = df_features.fillna(method='bfill')
        
        # Drop rows with any remaining NaNs (only if there are still many)
        remaining_nans = df_features.isnull().sum().sum()
        if remaining_nans > 0:
            logger.warning(f"Still have {remaining_nans} NaN values after forward/backward fill")
            
            # Only drop rows if we have too many NaNs
            if remaining_nans > len(df_features) * 0.1:  # More than 10% of data
                initial_rows = len(df_features)
                df_features = df_features.dropna()
                logger.info(f"Removed {initial_rows - len(df_features)} rows with NaN values after feature engineering")
            else:
                logger.info("Keeping rows with some NaN values (less than 10% of data)")
        
        # Store feature information
        self.feature_groups = {
            'technical': [col for col in df_features.columns if any(x in col for x in ['RSI', 'MACD', 'BB_', 'ADX', 'AROON', 'CCI', 'WILLR', 'STOCH', 'ROC', 'MOM', 'ATR', 'NATR', 'TRANGE', 'OBV', 'AD', 'ADOSC', 'MFI', 'DOJI', 'HAMMER', 'ENGULFING', 'MORNINGSTAR', 'EVENINGSTAR'])],
            'microstructure': [col for col in df_features.columns if any(x in col for x in ['HL_Spread', 'PER', 'VPT', 'Price_Velocity', 'Price_Acceleration', 'Momentum_Divergence'])],
            'statistical': [col for col in df_features.columns if any(x in col for x in ['ZScore', 'Percentile', 'Skewness', 'Kurtosis', 'IQR', 'CV', 'Hurst'])],
            'time_based': [col for col in df_features.columns if any(x in col for x in ['DayOfWeek', 'Month', 'Quarter', 'Year', 'WeekOfYear', 'IsMonthEnd', 'IsQuarterEnd', 'IsYearEnd', 'DaysSinceStart', 'DaysToMonthEnd', 'Month_Sin', 'Month_Cos', 'DayOfWeek_Sin', 'DayOfWeek_Cos'])],
            'sentiment': [col for col in df_features.columns if any(x in col for x in ['Sentiment', 'Tweet', 'User', 'Engagement', 'Fear_Greed'])],
            'cross_asset': [col for col in df_features.columns if any(x in col for x in ['_vs_', '_Corr_', '_Beta_', 'Market_Breadth'])]
        }
        
        logger.info("Feature engineering pipeline completed successfully!")
        logger.info(f"Final dataset: {len(df_features)} rows, {len(df_features.columns)} columns")
        
        # Log feature group statistics
        for group, features in self.feature_groups.items():
            logger.info(f"{group.capitalize()} features: {len(features)}")
        
        return df_features


def main():
    """
    Main function to demonstrate the feature engineering pipeline
    """
    print("Advanced Feature Engineering Pipeline Demo")
    print("=" * 50)
    
    engineer = AdvancedFeatureEngineer()
    
    print("This module provides advanced feature engineering capabilities:")
    print("1. Advanced Technical Indicators (TA-Lib)")
    print("2. Market Microstructure Features")
    print("3. Statistical Features")
    print("4. Time-based Features")
    print("5. Sentiment Features")
    print("6. Cross-asset Features")
    print("\nTo use this module:")
    print("1. Pass your preprocessed data to engineer.run_complete_feature_engineering()")
    print("2. Control which feature groups to include with the include_* parameters")
    print("3. Get a feature-rich dataset ready for deep learning models")


if __name__ == "__main__":
    main()
