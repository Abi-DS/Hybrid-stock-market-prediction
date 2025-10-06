"""
Data Sampler - Selects training windows and produces train/val/test splits.
"""

from __future__ import annotations

import logging
import random
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class DataSampler:
    """Samples data for retraining with deterministic splits."""
    
    def __init__(
        self,
        lookback_days: int = 540,  # 18 months
        min_samples: int = 1000,
        test_size: float = 0.2,
        val_size: float = 0.2,
        random_seed: int = 42
    ):
        self.lookback_days = lookback_days
        self.min_samples = min_samples
        self.test_size = test_size
        self.val_size = val_size
        self.random_seed = random_seed
        
        # Set random seed for reproducibility
        random.seed(random_seed)
        np.random.seed(random_seed)
    
    def sample_training_data(
        self,
        data_source: str,
        end_date: Optional[datetime] = None,
        symbols: Optional[List[str]] = None
    ) -> Dict[str, pd.DataFrame]:
        """Sample training data from various sources."""
        
        if end_date is None:
            end_date = datetime.now()
        
        start_date = end_date - timedelta(days=self.lookback_days)
        
        logger.info(f"Sampling data from {start_date.date()} to {end_date.date()}")
        
        # Load data from different sources
        data_sources = {
            "prediction_logs": self._load_prediction_logs(data_source, start_date, end_date),
            "market_data": self._load_market_data(data_source, start_date, end_date, symbols),
            "sentiment_data": self._load_sentiment_data(data_source, start_date, end_date),
            "volatility_data": self._load_volatility_data(data_source, start_date, end_date)
        }
        
        # Combine and clean data
        combined_data = self._combine_data_sources(data_sources)
        
        if len(combined_data) < self.min_samples:
            raise ValueError(
                f"Insufficient data: {len(combined_data)} samples < {self.min_samples} minimum"
            )
        
        # Create train/val/test splits
        splits = self._create_splits(combined_data)
        
        logger.info(f"Created splits: train={len(splits['train'])}, "
                   f"val={len(splits['validation'])}, test={len(splits['test'])}")
        
        return splits
    
    def _load_prediction_logs(
        self,
        data_source: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Load prediction logs from monitoring system."""
        try:
            logs_dir = Path(data_source) / "logs"
            
            # Load recent prediction logs
            all_logs = []
            current_date = start_date
            
            while current_date <= end_date:
                log_file = logs_dir / f"predictions_{current_date.strftime('%Y%m%d')}.parquet"
                
                if log_file.exists():
                    try:
                        df = pd.read_parquet(log_file)
                        # Filter to date range
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        df = df[(df['timestamp'] >= start_date) & (df['timestamp'] <= end_date)]
                        all_logs.append(df)
                    except Exception as e:
                        logger.warning(f"Failed to load {log_file}: {e}")
                
                current_date += timedelta(days=1)
            
            if all_logs:
                logs_df = pd.concat(all_logs, ignore_index=True)
                logger.info(f"Loaded {len(logs_df)} prediction log entries")
                return logs_df
            else:
                logger.warning("No prediction logs found")
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Failed to load prediction logs: {e}")
            return pd.DataFrame()
    
    def _load_market_data(
        self,
        data_source: str,
        start_date: datetime,
        end_date: datetime,
        symbols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Load market data (OHLCV, features)."""
        try:
            # Look for processed datasets
            data_dir = Path(data_source)
            
            # Find the most recent processed dataset
            dataset_files = list(data_dir.glob("final_with_volatility_*.csv"))
            
            if not dataset_files:
                logger.warning("No processed market data found")
                return pd.DataFrame()
            
            # Use the most recent file
            latest_file = max(dataset_files, key=lambda x: x.stat().st_mtime)
            
            df = pd.read_csv(latest_file)
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Filter to date range
            df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
            
            # Filter symbols if specified
            if symbols and 'Symbol' in df.columns:
                df = df[df['Symbol'].isin(symbols)]
            
            logger.info(f"Loaded {len(df)} market data records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load market data: {e}")
            return pd.DataFrame()
    
    def _load_sentiment_data(
        self,
        data_source: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Load sentiment data."""
        try:
            sentiment_file = Path(data_source) / "sentiment_daily_features.csv"
            
            if not sentiment_file.exists():
                logger.warning("No sentiment data found")
                return pd.DataFrame()
            
            df = pd.read_csv(sentiment_file)
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Filter to date range
            df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
            
            logger.info(f"Loaded {len(df)} sentiment records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load sentiment data: {e}")
            return pd.DataFrame()
    
    def _load_volatility_data(
        self,
        data_source: str,
        start_date: datetime,
        end_date: datetime
    ) -> pd.DataFrame:
        """Load volatility data."""
        try:
            volatility_file = Path(data_source) / "volatility_features.csv"
            
            if not volatility_file.exists():
                logger.warning("No volatility data found")
                return pd.DataFrame()
            
            df = pd.read_csv(volatility_file)
            df['Date'] = pd.to_datetime(df['Date'])
            
            # Filter to date range
            df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)]
            
            logger.info(f"Loaded {len(df)} volatility records")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load volatility data: {e}")
            return pd.DataFrame()
    
    def _combine_data_sources(self, data_sources: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Combine data from multiple sources."""
        combined_data = None
        
        for source_name, df in data_sources.items():
            if df.empty:
                continue
            
            logger.info(f"Combining {source_name}: {len(df)} records")
            
            if combined_data is None:
                combined_data = df.copy()
            else:
                # Merge on Date column
                if 'Date' in df.columns and 'Date' in combined_data.columns:
                    combined_data = pd.merge(
                        combined_data,
                        df,
                        on='Date',
                        how='outer',
                        suffixes=('', f'_{source_name}')
                    )
                else:
                    logger.warning(f"Cannot merge {source_name}: no Date column")
        
        if combined_data is None:
            raise ValueError("No data sources available")
        
        # Clean and prepare data
        combined_data = self._clean_combined_data(combined_data)
        
        return combined_data
    
    def _clean_combined_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and prepare combined data for training."""
        logger.info(f"Cleaning combined data: {len(df)} records, {len(df.columns)} columns")
        
        # Sort by date
        if 'Date' in df.columns:
            df = df.sort_values('Date').reset_index(drop=True)
        
        # Handle missing values
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(method='ffill').fillna(method='bfill')
        
        # Remove rows with all NaN values
        df = df.dropna(how='all')
        
        # Remove infinite values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        
        logger.info(f"Cleaned data: {len(df)} records remaining")
        
        return df
    
    def _create_splits(self, data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Create train/validation/test splits."""
        
        # Ensure data is sorted by date
        if 'Date' in data.columns:
            data = data.sort_values('Date').reset_index(drop=True)
        
        # Use time-based splitting to avoid data leakage
        total_samples = len(data)
        
        # Calculate split indices
        test_start_idx = int(total_samples * (1 - self.test_size))
        val_start_idx = int(test_start_idx * (1 - self.val_size))
        
        # Create splits
        train_data = data.iloc[:val_start_idx].copy()
        val_data = data.iloc[val_start_idx:test_start_idx].copy()
        test_data = data.iloc[test_start_idx:].copy()
        
        # Ensure minimum samples in each split
        if len(train_data) < self.min_samples // 2:
            raise ValueError(f"Insufficient training samples: {len(train_data)}")
        
        if len(val_data) < 100:
            logger.warning(f"Low validation samples: {len(val_data)}")
        
        if len(test_data) < 100:
            logger.warning(f"Low test samples: {len(test_data)}")
        
        return {
            "train": train_data,
            "validation": val_data,
            "test": test_data
        }
    
    def create_feature_target_split(
        self,
        data: pd.DataFrame,
        target_column: str = "Close",
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Create feature and target arrays."""
        
        if feature_columns is None:
            # Use all numeric columns except target
            numeric_columns = data.select_dtypes(include=[np.number]).columns.tolist()
            if target_column in numeric_columns:
                numeric_columns.remove(target_column)
            feature_columns = numeric_columns
        
        # Ensure all feature columns exist
        missing_features = [col for col in feature_columns if col not in data.columns]
        if missing_features:
            logger.warning(f"Missing features: {missing_features}")
            feature_columns = [col for col in feature_columns if col in data.columns]
        
        # Create feature and target arrays
        X = data[feature_columns].copy()
        y = data[target_column].copy()
        
        # Remove rows with missing target
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        logger.info(f"Created feature matrix: {X.shape}, target vector: {y.shape}")
        
        return X, y
    
    def save_splits(
        self,
        splits: Dict[str, pd.DataFrame],
        output_dir: str,
        prefix: str = "retrain"
    ) -> Dict[str, str]:
        """Save data splits to files."""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        for split_name, data in splits.items():
            filename = f"{prefix}_{split_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            filepath = output_path / filename
            
            data.to_csv(filepath, index=False)
            saved_files[split_name] = str(filepath)
            
            logger.info(f"Saved {split_name} split: {len(data)} samples to {filepath}")
        
        return saved_files
    
    def get_data_summary(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Get summary statistics of the data."""
        summary = {
            "total_samples": len(data),
            "date_range": None,
            "columns": list(data.columns),
            "numeric_columns": data.select_dtypes(include=[np.number]).columns.tolist(),
            "missing_values": data.isnull().sum().to_dict(),
            "data_types": data.dtypes.to_dict()
        }
        
        if 'Date' in data.columns:
            summary["date_range"] = {
                "start": data['Date'].min().isoformat(),
                "end": data['Date'].max().isoformat()
            }
        
        return summary


class StratifiedDataSampler(DataSampler):
    """Data sampler with stratification support."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stratify_column = kwargs.get('stratify_column', None)
    
    def _create_splits(self, data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Create stratified train/validation/test splits."""
        
        if self.stratify_column and self.stratify_column in data.columns:
            return self._create_stratified_splits(data)
        else:
            return super()._create_splits(data)
    
    def _create_stratified_splits(self, data: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """Create stratified splits based on a categorical column."""
        
        # Create stratification bins
        stratify_col = data[self.stratify_column]
        
        # For continuous variables, create bins
        if pd.api.types.is_numeric_dtype(stratify_col):
            stratify_col = pd.cut(stratify_col, bins=5, labels=False)
        
        # First split: train vs (val + test)
        train_data, temp_data, train_strat, temp_strat = train_test_split(
            data,
            stratify_col,
            test_size=(self.test_size + self.val_size),
            random_state=self.random_seed,
            stratify=stratify_col
        )
        
        # Second split: val vs test
        val_size_adjusted = self.val_size / (self.test_size + self.val_size)
        val_data, test_data = train_test_split(
            temp_data,
            test_size=(1 - val_size_adjusted),
            random_state=self.random_seed,
            stratify=temp_strat
        )
        
        return {
            "train": train_data,
            "validation": val_data,
            "test": test_data
        }


