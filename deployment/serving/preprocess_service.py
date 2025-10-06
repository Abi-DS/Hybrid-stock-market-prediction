"""
Preprocessing Service for Stock Market Forecasting

This module provides preprocessing capabilities for incoming data,
including feature scaling, normalization, and data validation.
"""

import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any, Union, Tuple
from pathlib import Path
import json
import pickle
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.impute import SimpleImputer
import joblib

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class PreprocessingConfig:
    """Configuration for preprocessing pipeline."""
    scaler_type: str = 'standard'  # 'standard', 'minmax', 'robust'
    handle_missing: str = 'mean'  # 'mean', 'median', 'mode', 'drop'
    feature_selection: Optional[List[str]] = None
    window_size: int = 30
    feature_columns: Optional[List[str]] = None
    target_column: str = 'close'
    normalize_features: bool = True
    remove_outliers: bool = False
    outlier_threshold: float = 3.0


class PreprocessService:
    """Service for preprocessing stock market data."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize preprocessing service."""
        self.config = PreprocessingConfig(**config)
        self.scaler = None
        self.imputer = None
        self.feature_selector = None
        self.preprocessing_pipeline = None
        self._initialized = False
        
        # Feature engineering parameters
        self.technical_indicators = [
            'rsi', 'macd', 'bollinger_upper', 'bollinger_lower',
            'adx', 'aroon_up', 'aroon_down', 'cci', 'williams_r',
            'stochastic_k', 'stochastic_d', 'roc', 'momentum',
            'atr', 'obv', 'mfi'
        ]
        
        self.price_features = ['open', 'high', 'low', 'close', 'volume']
        self.derived_features = ['returns', 'log_returns', 'volatility']
        
    async def initialize(self):
        """Initialize the preprocessing service."""
        if self._initialized:
            return
        
        logger.info("Initializing preprocessing service...")
        
        try:
            # Initialize scaler
            self._initialize_scaler()
            
            # Initialize imputer
            self._initialize_imputer()
            
            # Initialize feature selector
            self._initialize_feature_selector()
            
            # Create preprocessing pipeline
            self._create_preprocessing_pipeline()
            
            self._initialized = True
            logger.info("Preprocessing service initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize preprocessing service: {e}")
            raise
    
    def _initialize_scaler(self):
        """Initialize the scaler based on configuration."""
        if self.config.scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif self.config.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.config.scaler_type == 'robust':
            self.scaler = RobustScaler()
        else:
            logger.warning(f"Unknown scaler type: {self.config.scaler_type}, using StandardScaler")
            self.scaler = StandardScaler()
    
    def _initialize_imputer(self):
        """Initialize the imputer for handling missing values."""
        if self.config.handle_missing == 'mean':
            self.imputer = SimpleImputer(strategy='mean')
        elif self.config.handle_missing == 'median':
            self.imputer = SimpleImputer(strategy='median')
        elif self.config.handle_missing == 'mode':
            self.imputer = SimpleImputer(strategy='most_frequent')
        else:
            self.imputer = SimpleImputer(strategy='mean')
    
    def _initialize_feature_selector(self):
        """Initialize feature selector if needed."""
        # For now, we'll use all features
        # In practice, you might want to implement feature selection
        self.feature_selector = None
    
    def _create_preprocessing_pipeline(self):
        """Create the preprocessing pipeline."""
        # This would typically be a sklearn Pipeline
        # For now, we'll handle preprocessing steps manually
        self.preprocessing_pipeline = {
            'scaler': self.scaler,
            'imputer': self.imputer,
            'feature_selector': self.feature_selector
        }
    
    async def preprocess_window(
        self,
        window: List[List[float]],
        symbol: str = None,
        fast_path: bool = False
    ) -> np.ndarray:
        """Preprocess a window of data for prediction."""
        try:
            # Convert to numpy array
            data = np.array(window)
            
            if data.size == 0:
                raise ValueError("Empty window data")
            
            # Basic validation
            data = self._validate_data(data)
            
            if fast_path:
                # Skip expensive operations for fast path
                return self._fast_preprocess(data)
            
            # Full preprocessing pipeline
            processed_data = await self._full_preprocess(data, symbol)
            
            return processed_data
            
        except Exception as e:
            logger.error(f"Preprocessing failed: {e}")
            raise
    
    def _validate_data(self, data: np.ndarray) -> np.ndarray:
        """Validate and clean input data."""
        # Check for NaN values
        if np.any(np.isnan(data)):
            logger.warning("NaN values detected in input data")
            data = np.nan_to_num(data, nan=0.0)
        
        # Check for infinite values
        if np.any(np.isinf(data)):
            logger.warning("Infinite values detected in input data")
            data = np.nan_to_num(data, posinf=1e6, neginf=-1e6)
        
        # Check data shape
        if data.ndim != 2:
            raise ValueError(f"Expected 2D array, got {data.ndim}D")
        
        if data.shape[0] == 0:
            raise ValueError("Empty data array")
        
        return data
    
    def _fast_preprocess(self, data: np.ndarray) -> np.ndarray:
        """Fast preprocessing for real-time inference."""
        # Basic normalization only
        if self.config.normalize_features:
            # Simple min-max normalization
            data_min = np.min(data, axis=0, keepdims=True)
            data_max = np.max(data, axis=0, keepdims=True)
            
            # Avoid division by zero
            data_range = data_max - data_min
            data_range[data_range == 0] = 1.0
            
            data = (data - data_min) / data_range
        
        return data.astype(np.float32)
    
    async def _full_preprocess(self, data: np.ndarray, symbol: str = None) -> np.ndarray:
        """Full preprocessing pipeline."""
        # Handle missing values
        if self.imputer:
            data = self.imputer.fit_transform(data)
        
        # Remove outliers if configured
        if self.config.remove_outliers:
            data = self._remove_outliers(data)
        
        # Feature engineering
        data = await self._engineer_features(data, symbol)
        
        # Scale features
        if self.scaler and self.config.normalize_features:
            data = self.scaler.fit_transform(data)
        
        # Feature selection
        if self.feature_selector:
            data = self.feature_selector.transform(data)
        
        return data.astype(np.float32)
    
    def _remove_outliers(self, data: np.ndarray, threshold: float = None) -> np.ndarray:
        """Remove outliers using Z-score method."""
        if threshold is None:
            threshold = self.config.outlier_threshold
        
        # Calculate Z-scores
        z_scores = np.abs((data - np.mean(data, axis=0)) / np.std(data, axis=0))
        
        # Keep data points within threshold
        mask = np.all(z_scores < threshold, axis=1)
        
        if np.sum(mask) < len(data) * 0.5:  # If more than 50% are outliers
            logger.warning("Too many outliers detected, skipping outlier removal")
            return data
        
        return data[mask]
    
    async def _engineer_features(self, data: np.ndarray, symbol: str = None) -> np.ndarray:
        """Engineer additional features."""
        # This is a simplified feature engineering
        # In practice, you might want to add more sophisticated features
        
        engineered_data = data.copy()
        
        # Add rolling statistics if we have enough data
        if data.shape[0] >= 5:
            # Rolling mean
            rolling_mean = np.mean(data, axis=0, keepdims=True)
            engineered_data = np.concatenate([engineed_data, rolling_mean], axis=1)
            
            # Rolling std
            rolling_std = np.std(data, axis=0, keepdims=True)
            engineered_data = np.concatenate([engineered_data, rolling_std], axis=1)
        
        return engineered_data
    
    async def preprocess_batch(
        self,
        batch_data: List[List[List[float]]],
        symbols: List[str] = None,
        fast_path: bool = False
    ) -> List[np.ndarray]:
        """Preprocess a batch of windows."""
        processed_batch = []
        
        for i, window in enumerate(batch_data):
            symbol = symbols[i] if symbols else None
            processed_window = await self.preprocess_window(window, symbol, fast_path)
            processed_batch.append(processed_window)
        
        return processed_batch
    
    async def fit_preprocessing(self, training_data: np.ndarray):
        """Fit preprocessing parameters on training data."""
        logger.info("Fitting preprocessing parameters...")
        
        try:
            # Fit imputer
            if self.imputer:
                self.imputer.fit(training_data)
            
            # Fit scaler
            if self.scaler:
                self.scaler.fit(training_data)
            
            # Fit feature selector if available
            if self.feature_selector:
                self.feature_selector.fit(training_data)
            
            logger.info("Preprocessing parameters fitted successfully")
            
        except Exception as e:
            logger.error(f"Failed to fit preprocessing parameters: {e}")
            raise
    
    def save_preprocessing_pipeline(self, path: str):
        """Save the preprocessing pipeline."""
        try:
            pipeline_data = {
                'scaler': self.scaler,
                'imputer': self.imputer,
                'feature_selector': self.feature_selector,
                'config': self.config
            }
            
            joblib.dump(pipeline_data, path)
            logger.info(f"Preprocessing pipeline saved to {path}")
            
        except Exception as e:
            logger.error(f"Failed to save preprocessing pipeline: {e}")
            raise
    
    def load_preprocessing_pipeline(self, path: str):
        """Load the preprocessing pipeline."""
        try:
            pipeline_data = joblib.load(path)
            
            self.scaler = pipeline_data.get('scaler')
            self.imputer = pipeline_data.get('imputer')
            self.feature_selector = pipeline_data.get('feature_selector')
            
            # Update config if available
            if 'config' in pipeline_data:
                self.config = pipeline_data['config']
            
            logger.info(f"Preprocessing pipeline loaded from {path}")
            
        except Exception as e:
            logger.error(f"Failed to load preprocessing pipeline: {e}")
            raise
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        feature_names = []
        
        # Add price features
        feature_names.extend(self.price_features)
        
        # Add technical indicators
        feature_names.extend(self.technical_indicators)
        
        # Add derived features
        feature_names.extend(self.derived_features)
        
        return feature_names
    
    def get_preprocessing_info(self) -> Dict[str, Any]:
        """Get information about the preprocessing pipeline."""
        return {
            'scaler_type': self.config.scaler_type,
            'handle_missing': self.config.handle_missing,
            'window_size': self.config.window_size,
            'normalize_features': self.config.normalize_features,
            'remove_outliers': self.config.remove_outliers,
            'outlier_threshold': self.config.outlier_threshold,
            'feature_count': len(self.get_feature_names()),
            'initialized': self._initialized
        }


class FeatureEngineer:
    """Advanced feature engineering for stock market data."""
    
    def __init__(self, config: Dict[str, Any] = None):
        """Initialize feature engineer."""
        self.config = config or {}
        self.lookback_periods = self.config.get('lookback_periods', [5, 10, 20, 30])
        
    def calculate_technical_indicators(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators."""
        df = data.copy()
        
        # RSI
        df['rsi'] = self._calculate_rsi(df['close'])
        
        # MACD
        macd_data = self._calculate_macd(df['close'])
        df['macd'] = macd_data['macd']
        df['macd_signal'] = macd_data['signal']
        df['macd_histogram'] = macd_data['histogram']
        
        # Bollinger Bands
        bb_data = self._calculate_bollinger_bands(df['close'])
        df['bollinger_upper'] = bb_data['upper']
        df['bollinger_lower'] = bb_data['lower']
        df['bollinger_middle'] = bb_data['middle']
        
        # ADX
        df['adx'] = self._calculate_adx(df)
        
        # Aroon
        aroon_data = self._calculate_aroon(df)
        df['aroon_up'] = aroon_data['up']
        df['aroon_down'] = aroon_data['down']
        
        return df
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate RSI indicator."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Dict[str, pd.Series]:
        """Calculate MACD indicator."""
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        signal_line = macd.ewm(span=signal).mean()
        histogram = macd - signal_line
        
        return {
            'macd': macd,
            'signal': signal_line,
            'histogram': histogram
        }
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, std_dev: float = 2) -> Dict[str, pd.Series]:
        """Calculate Bollinger Bands."""
        middle = prices.rolling(window=period).mean()
        std = prices.rolling(window=period).std()
        upper = middle + (std * std_dev)
        lower = middle - (std * std_dev)
        
        return {
            'upper': upper,
            'middle': middle,
            'lower': lower
        }
    
    def _calculate_adx(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Calculate ADX indicator."""
        high = df['high']
        low = df['low']
        close = df['close']
        
        # True Range
        tr1 = high - low
        tr2 = abs(high - close.shift())
        tr3 = abs(low - close.shift())
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        
        # Directional Movement
        dm_plus = high.diff()
        dm_minus = -low.diff()
        
        dm_plus = dm_plus.where((dm_plus > dm_minus) & (dm_plus > 0), 0)
        dm_minus = dm_minus.where((dm_minus > dm_plus) & (dm_minus > 0), 0)
        
        # Smoothed values
        atr = tr.rolling(window=period).mean()
        di_plus = 100 * (dm_plus.rolling(window=period).mean() / atr)
        di_minus = 100 * (dm_minus.rolling(window=period).mean() / atr)
        
        # ADX
        dx = 100 * abs(di_plus - di_minus) / (di_plus + di_minus)
        adx = dx.rolling(window=period).mean()
        
        return adx
    
    def _calculate_aroon(self, df: pd.DataFrame, period: int = 14) -> Dict[str, pd.Series]:
        """Calculate Aroon indicator."""
        high = df['high']
        low = df['low']
        
        aroon_up = []
        aroon_down = []
        
        for i in range(len(df)):
            if i < period:
                aroon_up.append(np.nan)
                aroon_down.append(np.nan)
            else:
                # Aroon Up
                high_period = high.iloc[i-period+1:i+1]
                highest_high_idx = high_period.idxmax()
                aroon_up.append(((period - (i - high_period.index.get_loc(highest_high_idx))) / period) * 100)
                
                # Aroon Down
                low_period = low.iloc[i-period+1:i+1]
                lowest_low_idx = low_period.idxmin()
                aroon_down.append(((period - (i - low_period.index.get_loc(lowest_low_idx))) / period) * 100)
        
        return {
            'up': pd.Series(aroon_up, index=df.index),
            'down': pd.Series(aroon_down, index=df.index)
        }


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test_preprocess_service():
        """Test the preprocessing service."""
        config = {
            'scaler_type': 'standard',
            'handle_missing': 'mean',
            'window_size': 30,
            'normalize_features': True,
            'remove_outliers': False
        }
        
        service = PreprocessService(config)
        await service.initialize()
        
        # Test data
        test_window = np.random.randn(30, 10).tolist()
        
        try:
            processed = await service.preprocess_window(test_window, fast_path=True)
            print(f"Processed data shape: {processed.shape}")
            print(f"Preprocessing info: {service.get_preprocessing_info()}")
            
        except Exception as e:
            print(f"Test failed: {e}")
    
    asyncio.run(test_preprocess_service())
