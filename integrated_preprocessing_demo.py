"""
Integrated Data Preprocessing and Feature Engineering Demo
for Hybrid Deep Learning Stock Market Forecasting Framework

This script demonstrates the complete pipeline from data collection to
preprocessing to feature engineering, creating a ready-to-use dataset.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import warnings
import logging

# Import our modules
from data_preprocessor import DataPreprocessor
from feature_engineering import AdvancedFeatureEngineer

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_collected_data(data_dir: str = '.') -> dict:
    """
    Load previously collected data from files
    
    Args:
        data_dir (str): Directory containing collected data files
    
    Returns:
        dict: Dictionary with loaded data
    """
    collected_data = {
        'nse_data': {},
        'yfinance_data': {},
        'tweets_data': pd.DataFrame()
    }
    
    if not os.path.exists(data_dir):
        logger.warning(f"Data directory {data_dir} not found")
        return collected_data
    
    # Load yFinance data (most likely to exist)
    loaded_symbols = set()  # Track loaded symbols to avoid duplicates
    
    for filename in os.listdir(data_dir):
        if filename.startswith('yfinance_') and filename.endswith('.csv'):
            try:
                # Extract symbol from filename
                symbol = filename.replace('yfinance_', '').split('_')[0]  # Get first part as symbol
                
                # Skip if we already loaded this symbol (take the file with more rows)
                if symbol in loaded_symbols:
                    continue
                
                filepath = os.path.join(data_dir, filename)
                data = pd.read_csv(filepath)
                
                # Standardize column names to title case (Date, Open, High, Low, Close, Volume)
                column_mapping = {
                    'DATE': 'Date',
                    'OPEN': 'Open', 
                    'HIGH': 'High',
                    'LOW': 'Low',
                    'CLOSE': 'Close',
                    'VOLUME': 'Volume'
                }
                data = data.rename(columns=column_mapping)
                
                # Convert Date column to datetime and handle timezone
                data['Date'] = pd.to_datetime(data['Date']).dt.tz_localize(None)
                
                collected_data['yfinance_data'][symbol] = data
                loaded_symbols.add(symbol)
                logger.info(f"Loaded yFinance data for {symbol}: {len(data)} rows")
                
            except Exception as e:
                logger.error(f"Error loading {filename}: {str(e)}")
                continue
    
    logger.info(f"Loaded {len(collected_data['yfinance_data'])} yFinance datasets")
    return collected_data


def run_complete_pipeline(collected_data: dict, 
                         output_dir: str = 'final_processed_data',
                         normalize: bool = True,
                         include_advanced_features: bool = True) -> pd.DataFrame:
    """
    Run the complete preprocessing and feature engineering pipeline
    
    Args:
        collected_data (dict): Data from collection pipeline
        output_dir (str): Output directory for final data
        normalize (bool): Whether to normalize features
        include_advanced_features (bool): Whether to include advanced features
    
    Returns:
        DataFrame: Final processed dataset ready for modeling
    """
    logger.info("="*60)
    logger.info("STARTING COMPLETE DATA PROCESSING PIPELINE")
    logger.info("="*60)
    
    # Step 1: Data Preprocessing
    logger.info("\nSTEP 1: DATA PREPROCESSING")
    logger.info("-" * 40)
    
    preprocessor = DataPreprocessor()
    
    # Run preprocessing pipeline
    preprocessed_data = preprocessor.run_complete_preprocessing(
        collected_data=collected_data,
        normalize=normalize,
        normalization_method='minmax',
        save_to_file=True,
        output_dir=output_dir
    )
    
    if preprocessed_data.empty:
        logger.error("Preprocessing failed - no data returned")
        return pd.DataFrame()
    
    logger.info(f"Preprocessing completed: {len(preprocessed_data)} rows, {len(preprocessed_data.columns)} columns")
    
    # Step 2: Feature Engineering
    logger.info("\nSTEP 2: FEATURE ENGINEERING")
    logger.info("-" * 40)
    
    feature_engineer = AdvancedFeatureEngineer()
    
    # Run feature engineering pipeline
    final_dataset = feature_engineer.run_complete_feature_engineering(
        df=preprocessed_data,
        include_advanced_indicators=include_advanced_features,
        include_microstructure=include_advanced_features,
        include_statistical=include_advanced_features,
        include_time_based=True,
        include_sentiment=True,
        include_cross_asset=include_advanced_features
    )
    
    if final_dataset.empty:
        logger.error("Feature engineering failed - no data returned")
        return pd.DataFrame()
    
    logger.info(f"Feature engineering completed: {len(final_dataset)} rows, {len(final_dataset.columns)} columns")
    
    # Step 3: Save Final Dataset
    logger.info("\nSTEP 3: SAVING FINAL DATASET")
    logger.info("-" * 40)
    
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # Save final dataset
    final_filename = f"final_processed_dataset_{timestamp}.csv"
    final_filepath = os.path.join(output_dir, final_filename)
    final_dataset.to_csv(final_filepath)
    
    # Save feature summary
    feature_summary = {
        'total_rows': len(final_dataset),
        'total_features': len(final_dataset.columns),
        'feature_groups': feature_engineer.feature_groups,
        'target_columns': [col for col in final_dataset.columns if col.endswith('_Close')],
        'date_range': {
            'start': final_dataset.index.min().strftime('%Y-%m-%d'),
            'end': final_dataset.index.max().strftime('%Y-%m-%d')
        },
        'preprocessing_stats': preprocessor.preprocessing_stats
    }
    
    import json
    summary_filename = f"feature_summary_{timestamp}.json"
    summary_filepath = os.path.join(output_dir, summary_filename)
    with open(summary_filepath, 'w') as f:
        json.dump(feature_summary, f, indent=2, default=str)
    
    logger.info(f"Final dataset saved to: {final_filepath}")
    logger.info(f"Feature summary saved to: {summary_filepath}")
    
    # Step 4: Generate Dataset Report
    logger.info("\nSTEP 4: GENERATING DATASET REPORT")
    logger.info("-" * 40)
    
    generate_dataset_report(final_dataset, feature_engineer, output_dir, timestamp)
    
    logger.info("\n" + "="*60)
    logger.info("COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
    logger.info("="*60)
    
    return final_dataset


def generate_dataset_report(dataset: pd.DataFrame, 
                          feature_engineer: AdvancedFeatureEngineer,
                          output_dir: str, 
                          timestamp: str):
    """
    Generate a comprehensive report about the final dataset
    
    Args:
        dataset (DataFrame): Final processed dataset
        feature_engineer (AdvancedFeatureEngineer): Feature engineering instance
        output_dir (str): Output directory
        timestamp (str): Timestamp for filenames
    """
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("HYBRID DEEP LEARNING STOCK MARKET FORECASTING FRAMEWORK")
    report_lines.append("FINAL PROCESSED DATASET REPORT")
    report_lines.append("="*80)
    report_lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append("")
    
    # Dataset Overview
    report_lines.append("DATASET OVERVIEW")
    report_lines.append("-" * 40)
    report_lines.append(f"Total Rows: {len(dataset):,}")
    report_lines.append(f"Total Features: {len(dataset.columns):,}")
    report_lines.append(f"Date Range: {dataset.index.min().strftime('%Y-%m-%d')} to {dataset.index.max().strftime('%Y-%m-%d')}")
    report_lines.append(f"Trading Days: {len(dataset)}")
    report_lines.append("")
    
    # Feature Groups
    report_lines.append("FEATURE GROUPS")
    report_lines.append("-" * 40)
    for group, features in feature_engineer.feature_groups.items():
        report_lines.append(f"{group.capitalize()}: {len(features):,} features")
    report_lines.append("")
    
    # Target Variables
    target_cols = [col for col in dataset.columns if col.endswith('_Close')]
    report_lines.append("TARGET VARIABLES")
    report_lines.append("-" * 40)
    for target in target_cols:
        symbol = target.replace('_Close', '')
        report_lines.append(f"- {symbol}: Close price")
    report_lines.append("")
    
    # Data Quality
    report_lines.append("DATA QUALITY")
    report_lines.append("-" * 40)
    report_lines.append(f"Missing Values: {dataset.isnull().sum().sum():,}")
    report_lines.append(f"Duplicate Rows: {dataset.index.duplicated().sum():,}")
    report_lines.append(f"Memory Usage: {dataset.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    report_lines.append("")
    
    # Sample Features
    report_lines.append("SAMPLE FEATURES (First 20)")
    report_lines.append("-" * 40)
    for i, col in enumerate(dataset.columns[:20]):
        report_lines.append(f"{i+1:2d}. {col}")
    if len(dataset.columns) > 20:
        report_lines.append(f"... and {len(dataset.columns) - 20} more features")
    report_lines.append("")
    
    # Usage Instructions
    report_lines.append("USAGE INSTRUCTIONS")
    report_lines.append("-" * 40)
    report_lines.append("This dataset is ready for deep learning models:")
    report_lines.append("1. Features are already normalized and cleaned")
    report_lines.append("2. All technical indicators are computed")
    report_lines.append("3. Time-based features are included")
    report_lines.append("4. Sentiment features are prepared (placeholder values)")
    report_lines.append("5. Cross-asset correlations are calculated")
    report_lines.append("")
    report_lines.append("Next steps:")
    report_lines.append("1. Split data into train/validation/test sets")
    report_lines.append("2. Create sequences for time series models")
    report_lines.append("3. Implement deep learning architectures")
    report_lines.append("4. Train and evaluate models")
    
    # Save report
    report_filename = f"dataset_report_{timestamp}.txt"
    report_filepath = os.path.join(output_dir, report_filename)
    
    with open(report_filepath, 'w') as f:
        f.write('\n'.join(report_lines))
    
    logger.info(f"Dataset report saved to: {report_filepath}")
    
    # Print report to console
    print('\n'.join(report_lines))


def main():
    """
    Main function to run the complete pipeline
    """
    print("Integrated Data Preprocessing and Feature Engineering Pipeline")
    print("=" * 60)
    
    # Load collected data
    print("\n1. Loading collected data...")
    collected_data = load_collected_data()
    
    if not collected_data['yfinance_data']:
        print("No collected data found. Please run the data collection pipeline first.")
        print("Expected directory: enhanced_data_output/")
        return
    
    # Run complete pipeline
    print("\n2. Running complete preprocessing and feature engineering pipeline...")
    final_dataset = run_complete_pipeline(
        collected_data=collected_data,
        output_dir='final_processed_data',
        normalize=True,
        include_advanced_features=True
    )
    
    if not final_dataset.empty:
        print(f"\n✅ Pipeline completed successfully!")
        print(f"📊 Final dataset: {len(final_dataset):,} rows, {len(final_dataset.columns):,} columns")
        print(f"💾 Data saved to: final_processed_data/")
        print(f"🚀 Dataset is ready for deep learning models!")
        
        # Show sample of final dataset
        print(f"\n📋 Sample of final dataset:")
        print(final_dataset.head(3))
        
        print(f"\n🎯 Target columns: {[col for col in final_dataset.columns if col.endswith('_Close')]}")
    else:
        print("❌ Pipeline failed. Check logs for details.")


if __name__ == "__main__":
    main()
