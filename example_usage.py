"""
Example usage of the Stock Market Data Collection Pipeline
Demonstrates different ways to use the data collection system
"""

import pandas as pd
from datetime import datetime, timedelta
import os

# Import the data collection modules
from data_collector import main_data_collection_pipeline
from enhanced_data_collector import EnhancedDataCollector
from data_utils import print_data_summary


def example_basic_usage():
    """
    Example 1: Basic usage with minimal configuration
    """
    print("="*60)
    print("EXAMPLE 1: Basic Data Collection Usage")
    print("="*60)
    
    # Run basic pipeline (without Twitter credentials)
    try:
        combined_data = main_data_collection_pipeline(
            start_date='2023-06-01',
            end_date='2023-12-31',
            tweet_count=25,
            api_credentials=None,  # No Twitter credentials
            save_to_file=True
        )
        
        print("\nBasic pipeline completed successfully!")
        print(f"NSE symbols collected: {list(combined_data['nse_data'].keys())}")
        print(f"yFinance symbols collected: {list(combined_data['yfinance_data'].keys())}")
        
    except Exception as e:
        print(f"Basic pipeline error: {str(e)}")


def example_enhanced_usage():
    """
    Example 2: Enhanced usage with validation and cleaning
    """
    print("\n" + "="*60)
    print("EXAMPLE 2: Enhanced Data Collection with Validation")
    print("="*60)
    
    # Create enhanced collector instance
    collector = EnhancedDataCollector()
    
    try:
        # Run enhanced pipeline
        combined_data = collector.run_complete_pipeline(
            start_date='2023-06-01',
            end_date='2023-12-31',
            tweet_count=25,
            api_credentials=None,  # No Twitter credentials
            save_to_file=True,
            output_dir='example_output'
        )
        
        print("\nEnhanced pipeline completed successfully!")
        
        # Print comprehensive summary
        if 'data_summary' in combined_data:
            print_data_summary(combined_data['data_summary'])
        
        # Show collection statistics
        if 'collection_stats' in combined_data:
            stats = combined_data['collection_stats']
            print(f"\nCollection Statistics:")
            print(f"Successful symbols: {len(stats['successful_symbols'])}")
            print(f"Failed symbols: {len(stats['failed_symbols'])}")
            print(f"Total records: {stats['total_records_collected']}")
            print(f"Duration: {stats['duration']}")
        
    except Exception as e:
        print(f"Enhanced pipeline error: {str(e)}")


def example_custom_symbols():
    """
    Example 3: Custom symbols and date range
    """
    print("\n" + "="*60)
    print("EXAMPLE 3: Custom Symbols and Date Range")
    print("="*60)
    
    # Custom symbols for specific analysis
    custom_nse_symbols = ['RELIANCE', 'TCS', 'HDFC']
    custom_yfinance_symbols = ['^DJI', 'USDINR=X', 'GC=F']
    
    # Custom date range (last 6 months)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=180)
    
    collector = EnhancedDataCollector()
    
    try:
        # Collect only NSE data with custom symbols
        print("Collecting custom NSE data...")
        nse_data = collector.collect_nse_data_with_retry(
            symbols=custom_nse_symbols,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        # Collect only yfinance data with custom symbols
        print("\nCollecting custom yfinance data...")
        yfinance_data = collector.collect_yfinance_data_with_retry(
            symbols=custom_yfinance_symbols,
            start_date=start_date.strftime('%Y-%m-%d'),
            end_date=end_date.strftime('%Y-%m-%d')
        )
        
        print(f"\nCustom collection completed!")
        print(f"NSE symbols: {list(nse_data.keys())}")
        print(f"yFinance symbols: {list(yfinance_data.keys())}")
        
        # Save custom data
        custom_data = {
            "nse_data": nse_data,
            "yfinance_data": yfinance_data,
            "tweets_data": pd.DataFrame()  # Empty for this example
        }
        
        from data_utils import save_data_to_files
        saved_files = save_data_to_files(custom_data, 'custom_output')
        print(f"Saved {len(saved_files)} custom data files")
        
    except Exception as e:
        print(f"Custom collection error: {str(e)}")


def example_data_analysis():
    """
    Example 4: Basic data analysis on collected data
    """
    print("\n" + "="*60)
    print("EXAMPLE 4: Basic Data Analysis")
    print("="*60)
    
    try:
        # Try to load existing data files
        output_dir = 'example_output'
        if os.path.exists(output_dir):
            print(f"Loading data from {output_dir}...")
            
            # Find CSV files
            csv_files = [f for f in os.listdir(output_dir) if f.endswith('.csv')]
            
            if csv_files:
                print(f"Found {len(csv_files)} data files:")
                for file in csv_files:
                    filepath = os.path.join(output_dir, file)
                    data = pd.read_csv(filepath)
                    
                    print(f"\n{file}:")
                    print(f"  Shape: {data.shape}")
                    print(f"  Columns: {list(data.columns)}")
                    
                    if 'DATE' in data.columns:
                        data['DATE'] = pd.to_datetime(data['DATE'])
                        print(f"  Date range: {data['DATE'].min()} to {data['DATE'].max()}")
                    
                    if 'CLOSE' in data.columns:
                        print(f"  Close price range: {data['CLOSE'].min():.2f} to {data['CLOSE'].max():.2f}")
                    
                    # Show first few rows
                    print(f"  First few rows:")
                    print(data.head(3).to_string(index=False))
            else:
                print("No CSV files found. Run data collection first.")
        else:
            print(f"Output directory {output_dir} not found. Run data collection first.")
            
    except Exception as e:
        print(f"Data analysis error: {str(e)}")


def example_twitter_integration():
    """
    Example 5: Twitter data collection (requires credentials)
    """
    print("\n" + "="*60)
    print("EXAMPLE 5: Twitter Data Collection")
    print("="*60)
    
    print("Note: This example requires valid Twitter API credentials.")
    print("To use Twitter data collection:")
    print("1. Get Twitter API credentials from https://developer.twitter.com/")
    print("2. Update the credentials in the script")
    print("3. Uncomment the code below")
    
    # Uncomment and update with your credentials to use Twitter collection
    """
    twitter_credentials = {
        'consumer_key': 'YOUR_CONSUMER_KEY',
        'consumer_secret': 'YOUR_CONSUMER_SECRET',
        'access_token': 'YOUR_ACCESS_TOKEN',
        'access_token_secret': 'YOUR_ACCESS_TOKEN_SECRET'
    }
    
    collector = EnhancedDataCollector()
    
    try:
        # Collect only Twitter data
        tweets_data = collector.collect_twitter_data_with_retry(
            queries=['NIFTY', 'Reliance', 'Indian stocks'],
            tweet_count=50,
            api_credentials=twitter_credentials
        )
        
        if not tweets_data.empty:
            print(f"Collected {len(tweets_data)} tweets")
            print(f"Queries: {tweets_data['query'].unique()}")
            print(f"Date range: {tweets_data['created_at'].min()} to {tweets_data['created_at'].max()}")
            
            # Save Twitter data
            tweets_data.to_csv('twitter_data_example.csv', index=False)
            print("Twitter data saved to twitter_data_example.csv")
        else:
            print("No tweets collected")
            
    except Exception as e:
        print(f"Twitter collection error: {str(e)}")
    """


def main():
    """
    Main function to run all examples
    """
    print("STOCK MARKET DATA COLLECTION PIPELINE - EXAMPLES")
    print("="*60)
    
    # Run examples
    example_basic_usage()
    example_enhanced_usage()
    example_custom_symbols()
    example_data_analysis()
    example_twitter_integration()
    
    print("\n" + "="*60)
    print("ALL EXAMPLES COMPLETED!")
    print("="*60)
    print("\nNext steps:")
    print("1. Check the generated output directories for collected data")
    print("2. Review the log files for detailed information")
    print("3. Customize the configuration in config.py for your needs")
    print("4. Add your Twitter API credentials for sentiment analysis")
    print("5. Use the collected data for your deep learning models")


if __name__ == "__main__":
    main()
