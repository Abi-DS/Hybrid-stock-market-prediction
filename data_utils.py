"""
Utility functions for data validation, preprocessing, and analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import logging
from typing import Dict, List, Optional, Tuple

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_collection.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def validate_stock_data(data: pd.DataFrame, symbol: str, min_points: int = 100) -> bool:
    """
    Validate stock data for required columns and minimum data points
    
    Args:
        data (DataFrame): Stock data to validate
        symbol (str): Symbol name for logging
        min_points (int): Minimum required data points
    
    Returns:
        bool: True if data is valid, False otherwise
    """
    try:
        # Check if data is empty
        if data.empty:
            logger.warning(f"Data for {symbol} is empty")
            return False
        
        # Check minimum data points
        if len(data) < min_points:
            logger.warning(f"Data for {symbol} has insufficient points: {len(data)} < {min_points}")
            return False
        
        # Check required columns
        required_cols = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME']
        missing_cols = [col for col in required_cols if col not in data.columns]
        if missing_cols:
            logger.warning(f"Missing columns for {symbol}: {missing_cols}")
            return False
        
        # Check for DATE column
        if 'DATE' not in data.columns:
            logger.warning(f"Missing DATE column for {symbol}")
            return False
        
        # Check data types
        numeric_cols = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME']
        for col in numeric_cols:
            if not pd.api.types.is_numeric_dtype(data[col]):
                logger.warning(f"Column {col} for {symbol} is not numeric")
                return False
        
        # Check for negative values in price columns
        price_cols = ['OPEN', 'HIGH', 'LOW', 'CLOSE']
        for col in price_cols:
            if (data[col] <= 0).any():
                logger.warning(f"Negative or zero values found in {col} for {symbol}")
                return False
        
        # Check for negative volume
        if (data['VOLUME'] < 0).any():
            logger.warning(f"Negative volume values found for {symbol}")
            return False
        
        # Check date consistency
        if not pd.api.types.is_datetime64_any_dtype(data['DATE']):
            logger.warning(f"DATE column for {symbol} is not datetime type")
            return False
        
        # Check for duplicate dates
        if data['DATE'].duplicated().any():
            logger.warning(f"Duplicate dates found for {symbol}")
            return False
        
        logger.info(f"Data validation passed for {symbol}")
        return True
        
    except Exception as e:
        logger.error(f"Error validating data for {symbol}: {str(e)}")
        return False


def clean_stock_data(data: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """
    Clean and preprocess stock data
    
    Args:
        data (DataFrame): Raw stock data
        symbol (str): Symbol name for logging
    
    Returns:
        DataFrame: Cleaned data
    """
    try:
        logger.info(f"Cleaning data for {symbol}")
        
        # Make a copy to avoid modifying original
        cleaned_data = data.copy()
        
        # Remove rows with missing values
        initial_rows = len(cleaned_data)
        cleaned_data = cleaned_data.dropna()
        if len(cleaned_data) < initial_rows:
            logger.info(f"Removed {initial_rows - len(cleaned_data)} rows with missing values for {symbol}")
        
        # Sort by date
        cleaned_data = cleaned_data.sort_values('DATE').reset_index(drop=True)
        
        # Remove duplicate dates (keep first occurrence)
        initial_rows = len(cleaned_data)
        cleaned_data = cleaned_data.drop_duplicates(subset=['DATE'], keep='first')
        if len(cleaned_data) < initial_rows:
            logger.info(f"Removed {initial_rows - len(cleaned_data)} duplicate dates for {symbol}")
        
        # Ensure volume is positive
        cleaned_data['VOLUME'] = cleaned_data['VOLUME'].abs()
        
        # Calculate additional technical indicators
        cleaned_data = add_technical_indicators(cleaned_data)
        
        logger.info(f"Data cleaning completed for {symbol}: {len(cleaned_data)} records")
        return cleaned_data
        
    except Exception as e:
        logger.error(f"Error cleaning data for {symbol}: {str(e)}")
        return data


def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """
    Add basic technical indicators to the data
    
    Args:
        data (DataFrame): Stock data with OHLCV columns
    
    Returns:
        DataFrame: Data with additional technical indicators
    """
    try:
        # Calculate returns
        data['RETURN'] = data['CLOSE'].pct_change()
        data['LOG_RETURN'] = np.log(data['CLOSE'] / data['CLOSE'].shift(1))
        
        # Calculate moving averages
        data['SMA_5'] = data['CLOSE'].rolling(window=5).mean()
        data['SMA_20'] = data['CLOSE'].rolling(window=20).mean()
        data['SMA_50'] = data['CLOSE'].rolling(window=50).mean()
        
        # Calculate volatility (rolling standard deviation of returns)
        data['VOLATILITY_20'] = data['RETURN'].rolling(window=20).std()
        
        # Calculate RSI (Relative Strength Index)
        delta = data['CLOSE'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        # Calculate Bollinger Bands
        data['BB_MIDDLE'] = data['CLOSE'].rolling(window=20).mean()
        bb_std = data['CLOSE'].rolling(window=20).std()
        data['BB_UPPER'] = data['BB_MIDDLE'] + (bb_std * 2)
        data['BB_LOWER'] = data['BB_MIDDLE'] - (bb_std * 2)
        
        # Calculate MACD
        exp1 = data['CLOSE'].ewm(span=12, adjust=False).mean()
        exp2 = data['CLOSE'].ewm(span=26, adjust=False).mean()
        data['MACD'] = exp1 - exp2
        data['MACD_SIGNAL'] = data['MACD'].ewm(span=9, adjust=False).mean()
        data['MACD_HISTOGRAM'] = data['MACD'] - data['MACD_SIGNAL']
        
        return data
        
    except Exception as e:
        logger.error(f"Error adding technical indicators: {str(e)}")
        return data


def align_data_dates(data_dict: Dict[str, pd.DataFrame], 
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """
    Align all datasets to have the same date range
    
    Args:
        data_dict (dict): Dictionary containing different datasets
        start_date (str): Start date for alignment
        end_date (str): End date for alignment
    
    Returns:
        dict: Aligned datasets
    """
    try:
        logger.info("Aligning data dates across all datasets")
        
        # Convert dates to datetime
        if start_date:
            start_dt = pd.to_datetime(start_date)
        else:
            start_dt = None
            
        if end_date:
            end_dt = pd.to_datetime(end_date)
        else:
            end_dt = None
        
        aligned_data = {}
        
        for dataset_name, dataset in data_dict.items():
            if isinstance(dataset, dict):
                # Handle nested dictionaries (e.g., nse_data with multiple symbols)
                aligned_data[dataset_name] = {}
                for symbol, data in dataset.items():
                    if isinstance(data, pd.DataFrame) and not data.empty:
                        aligned_data[dataset_name][symbol] = align_single_dataset(
                            data, start_dt, end_dt
                        )
            elif isinstance(dataset, pd.DataFrame) and not dataset.empty:
                # Handle direct DataFrames (e.g., tweets_data)
                aligned_data[dataset_name] = align_single_dataset(dataset, start_dt, end_dt)
            else:
                aligned_data[dataset_name] = dataset
        
        logger.info("Data date alignment completed")
        return aligned_data
        
    except Exception as e:
        logger.error(f"Error aligning data dates: {str(e)}")
        return data_dict


def align_single_dataset(data: pd.DataFrame, 
                        start_dt: Optional[datetime],
                        end_dt: Optional[datetime]) -> pd.DataFrame:
    """
    Align a single dataset to the specified date range
    
    Args:
        data (DataFrame): Dataset to align
        start_dt (datetime): Start date
        end_dt (datetime): End date
    
    Returns:
        DataFrame: Aligned dataset
    """
    try:
        aligned_data = data.copy()
        
        # Filter by start date
        if start_dt is not None:
            aligned_data = aligned_data[aligned_data['DATE'] >= start_dt]
        
        # Filter by end date
        if end_dt is not None:
            aligned_data = aligned_data[aligned_data['DATE'] <= end_dt]
        
        # Sort by date
        aligned_data = aligned_data.sort_values('DATE').reset_index(drop=True)
        
        return aligned_data
        
    except Exception as e:
        logger.error(f"Error aligning single dataset: {str(e)}")
        return data


def create_output_directory(directory: str = 'data_output') -> str:
    """
    Create output directory if it doesn't exist
    
    Args:
        directory (str): Directory path to create
    
    Returns:
        str: Created directory path
    """
    try:
        if not os.path.exists(directory):
            os.makedirs(directory)
            logger.info(f"Created output directory: {directory}")
        return directory
    except Exception as e:
        logger.error(f"Error creating output directory: {str(e)}")
        return '.'


def save_data_to_files(data_dict: Dict, 
                      output_dir: str = 'data_output',
                      timestamp: Optional[str] = None) -> List[str]:
    """
    Save all datasets to CSV files
    
    Args:
        data_dict (dict): Dictionary containing all datasets
        output_dir (str): Output directory
        timestamp (str): Timestamp for filenames
    
    Returns:
        list: List of saved filenames
    """
    try:
        # Create output directory
        output_dir = create_output_directory(output_dir)
        
        # Generate timestamp if not provided
        if timestamp is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        saved_files = []
        
        for dataset_name, dataset in data_dict.items():
            if isinstance(dataset, dict):
                # Handle nested dictionaries (e.g., nse_data with multiple symbols)
                for symbol, data in dataset.items():
                    if isinstance(data, pd.DataFrame) and not data.empty:
                        filename = f"{dataset_name}_{symbol.replace(' ', '_').replace('^', '').replace('=', '_')}_{timestamp}.csv"
                        filepath = os.path.join(output_dir, filename)
                        data.to_csv(filepath, index=False)
                        saved_files.append(filepath)
                        logger.info(f"Saved {filename}")
                        
            elif isinstance(dataset, pd.DataFrame) and not dataset.empty:
                # Handle direct DataFrames (e.g., tweets_data)
                filename = f"{dataset_name}_{timestamp}.csv"
                filepath = os.path.join(output_dir, filename)
                dataset.to_csv(filepath, index=False)
                saved_files.append(filepath)
                logger.info(f"Saved {filename}")
        
        logger.info(f"Saved {len(saved_files)} files to {output_dir}")
        return saved_files
        
    except Exception as e:
        logger.error(f"Error saving data to files: {str(e)}")
        return []


def generate_data_summary(data_dict: Dict) -> Dict:
    """
    Generate a comprehensive summary of all collected data
    
    Args:
        data_dict (dict): Dictionary containing all datasets
    
    Returns:
        dict: Summary statistics
    """
    try:
        summary = {
            'collection_timestamp': datetime.now().isoformat(),
            'total_datasets': len(data_dict),
            'datasets': {}
        }
        
        for dataset_name, dataset in data_dict.items():
            if isinstance(dataset, dict):
                # Handle nested dictionaries
                summary['datasets'][dataset_name] = {
                    'type': 'nested_dict',
                    'symbols': list(dataset.keys()),
                    'total_symbols': len(dataset),
                    'symbol_details': {}
                }
                
                for symbol, data in dataset.items():
                    if isinstance(data, pd.DataFrame) and not data.empty:
                        summary['datasets'][dataset_name]['symbol_details'][symbol] = {
                            'rows': len(data),
                            'columns': list(data.columns),
                            'date_range': {
                                'start': data['DATE'].min().isoformat() if 'DATE' in data.columns else 'N/A',
                                'end': data['DATE'].max().isoformat() if 'DATE' in data.columns else 'N/A'
                            },
                            'missing_values': data.isnull().sum().to_dict()
                        }
                        
            elif isinstance(dataset, pd.DataFrame) and not dataset.empty:
                # Handle direct DataFrames
                summary['datasets'][dataset_name] = {
                    'type': 'dataframe',
                    'rows': len(dataset),
                    'columns': list(dataset.columns),
                    'date_range': {
                        'start': dataset['DATE'].min().isoformat() if 'DATE' in dataset.columns else 'N/A',
                        'end': dataset['DATE'].max().isoformat() if 'DATE' in dataset.columns else 'N/A'
                    },
                    'missing_values': dataset.isnull().sum().to_dict()
                }
            else:
                summary['datasets'][dataset_name] = {
                    'type': 'empty_or_invalid',
                    'status': 'No data available'
                }
        
        return summary
        
    except Exception as e:
        logger.error(f"Error generating data summary: {str(e)}")
        return {'error': str(e)}


def print_data_summary(summary: Dict):
    """
    Print a formatted data summary
    
    Args:
        summary (dict): Data summary dictionary
    """
    try:
        print("\n" + "="*60)
        print("COMPREHENSIVE DATA COLLECTION SUMMARY")
        print("="*60)
        
        print(f"Collection Timestamp: {summary.get('collection_timestamp', 'N/A')}")
        print(f"Total Datasets: {summary.get('total_datasets', 0)}")
        
        for dataset_name, dataset_info in summary.get('datasets', {}).items():
            print(f"\n{dataset_name.upper()}:")
            print(f"  Type: {dataset_info.get('type', 'N/A')}")
            
            if dataset_info.get('type') == 'nested_dict':
                print(f"  Total Symbols: {dataset_info.get('total_symbols', 0)}")
                for symbol, details in dataset_info.get('symbol_details', {}).items():
                    print(f"    {symbol}: {details.get('rows', 0)} rows")
                    if 'date_range' in details:
                        print(f"      Date Range: {details['date_range']['start']} to {details['date_range']['end']}")
                        
            elif dataset_info.get('type') == 'dataframe':
                print(f"  Rows: {dataset_info.get('rows', 0)}")
                print(f"  Columns: {', '.join(dataset_info.get('columns', []))}")
                if 'date_range' in dataset_info:
                    print(f"  Date Range: {dataset_info['date_range']['start']} to {dataset_info['date_range']['end']}")
        
        print("="*60)
        
    except Exception as e:
        logger.error(f"Error printing data summary: {str(e)}")
        print(f"Error displaying summary: {str(e)}")
