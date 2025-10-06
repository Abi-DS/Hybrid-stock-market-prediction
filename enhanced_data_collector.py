"""
Enhanced Data Collection Pipeline for Stock Market Forecasting Framework
Integrates with utility functions for better data handling and validation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import time
import logging
from typing import Dict, List, Optional, Tuple

# Import utility functions
from data_utils import (
    validate_stock_data, clean_stock_data, align_data_dates,
    save_data_to_files, generate_data_summary, print_data_summary,
    create_output_directory
)

# Import configuration
from config import (
    NSE_SYMBOLS, YFINANCE_SYMBOLS, TWITTER_QUERIES,
    DEFAULT_START_DATE, DEFAULT_END_DATE, DEFAULT_TWEET_COUNT,
    NSE_DELAY, YFINANCE_DELAY, TWITTER_DELAY,
    MAX_RETRIES, RETRY_DELAY, MIN_DATA_POINTS
)

warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('enhanced_data_collection.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class EnhancedDataCollector:
    """
    Enhanced data collector with integrated validation, cleaning, and error handling
    """
    
    def __init__(self):
        self.nse_data = {}
        self.yfinance_data = {}
        self.tweets_data = pd.DataFrame()
        self.collection_stats = {
            'start_time': None,
            'end_time': None,
            'successful_symbols': [],
            'failed_symbols': [],
            'total_records_collected': 0
        }
    
    def collect_nse_data_with_retry(self, symbols: List[str] = None, 
                                   start_date: str = None, 
                                   end_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Collect NSE data with retry mechanism and validation
        
        Args:
            symbols (list): List of NSE symbols to fetch
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
        
        Returns:
            dict: Dictionary with symbol as key and validated DataFrame as value
        """
        if symbols is None:
            symbols = NSE_SYMBOLS
        
        if start_date is None:
            start_date = DEFAULT_START_DATE
        
        if end_date is None:
            end_date = DEFAULT_END_DATE
        
        # Convert string dates to datetime objects for nsepy
        start_dt = datetime.strptime(start_date, '%Y-%m-%d')
        end_dt = datetime.strptime(end_date, '%Y-%m-%d')
        
        logger.info(f"Starting NSE data collection for {len(symbols)} symbols")
        
        for symbol in symbols:
            for attempt in range(MAX_RETRIES):
                try:
                    logger.info(f"Fetching NSE data for {symbol} (attempt {attempt + 1})")
                    
                    # Import nsepy here to handle import errors gracefully
                    try:
                        from nsepy import get_history
                    except ImportError:
                        logger.error("nsepy not available. Skipping NSE data collection.")
                        return {}
                    
                    # Handle NIFTY 50 index differently
                    if symbol == 'NIFTY 50':
                        data = get_history(symbol=symbol, start=start_dt, end=end_dt, index=True)
                    else:
                        data = get_history(symbol=symbol, start=start_dt, end=end_dt)
                    
                    if not data.empty:
                        # Standardize column names
                        data.columns = [col.upper() for col in data.columns]
                        
                        # Ensure we have the required columns
                        required_cols = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME']
                        if all(col in data.columns for col in required_cols):
                            # Select only required columns and reorder
                            data = data[required_cols]
                            data.index.name = 'DATE'
                            data = data.reset_index()
                            
                            # Convert date to datetime if it's not already
                            data['DATE'] = pd.to_datetime(data['DATE'])
                            
                            # Sort by date
                            data = data.sort_values('DATE').reset_index(drop=True)
                            
                            # Validate data
                            if validate_stock_data(data, symbol, MIN_DATA_POINTS):
                                # Clean and enhance data
                                cleaned_data = clean_stock_data(data, symbol)
                                self.nse_data[symbol] = cleaned_data
                                
                                self.collection_stats['successful_symbols'].append(symbol)
                                self.collection_stats['total_records_collected'] += len(cleaned_data)
                                
                                logger.info(f"Successfully collected and validated data for {symbol}: {len(cleaned_data)} records")
                                break  # Success, exit retry loop
                            else:
                                logger.warning(f"Data validation failed for {symbol}")
                                if attempt == MAX_RETRIES - 1:
                                    self.collection_stats['failed_symbols'].append(symbol)
                        else:
                            logger.warning(f"Missing required columns for {symbol}")
                            if attempt == MAX_RETRIES - 1:
                                self.collection_stats['failed_symbols'].append(symbol)
                    else:
                        logger.warning(f"No data returned for {symbol}")
                        if attempt == MAX_RETRIES - 1:
                            self.collection_stats['failed_symbols'].append(symbol)
                
                except Exception as e:
                    logger.error(f"Error fetching data for {symbol} (attempt {attempt + 1}): {str(e)}")
                    if attempt == MAX_RETRIES - 1:
                        self.collection_stats['failed_symbols'].append(symbol)
                    else:
                        time.sleep(RETRY_DELAY)
                        continue
                
                # Add delay between requests
                time.sleep(NSE_DELAY)
        
        logger.info(f"NSE data collection completed. Success: {len(self.collection_stats['successful_symbols'])}, Failed: {len(self.collection_stats['failed_symbols'])}")
        return self.nse_data
    
    def collect_yfinance_data_with_retry(self, symbols: List[str] = None, 
                                       start_date: str = None, 
                                       end_date: str = None) -> Dict[str, pd.DataFrame]:
        """
        Collect yfinance data with retry mechanism and validation
        
        Args:
            symbols (list): List of yfinance symbols to fetch
            start_date (str): Start date in 'YYYY-MM-DD' format
            end_date (str): End date in 'YYYY-MM-DD' format
        
        Returns:
            dict: Dictionary with symbol as key and validated DataFrame as value
        """
        if symbols is None:
            symbols = YFINANCE_SYMBOLS
        
        if start_date is None:
            start_date = DEFAULT_START_DATE
        
        if end_date is None:
            end_date = DEFAULT_END_DATE
        
        logger.info(f"Starting yfinance data collection for {len(symbols)} symbols")
        
        for symbol in symbols:
            for attempt in range(MAX_RETRIES):
                try:
                    logger.info(f"Fetching yfinance data for {symbol} (attempt {attempt + 1})")
                    
                    # Import yfinance here to handle import errors gracefully
                    try:
                        import yfinance as yf
                    except ImportError:
                        logger.error("yfinance not available. Skipping yfinance data collection.")
                        return {}
                    
                    ticker = yf.Ticker(symbol)
                    data = ticker.history(start=start_date, end=end_date)
                    
                    if not data.empty:
                        # Standardize column names
                        data.columns = [col.upper() for col in data.columns]
                        
                        # Ensure we have the required columns
                        required_cols = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME']
                        if all(col in data.columns for col in required_cols):
                            # Select only required columns and reorder
                            data = data[required_cols]
                            data.index.name = 'DATE'
                            data = data.reset_index()
                            
                            # Convert date to datetime if it's not already
                            data['DATE'] = pd.to_datetime(data['DATE'])
                            
                            # Sort by date
                            data = data.sort_values('DATE').reset_index(drop=True)
                            
                            # Validate data
                            if validate_stock_data(data, symbol, MIN_DATA_POINTS):
                                # Clean and enhance data
                                cleaned_data = clean_stock_data(data, symbol)
                                self.yfinance_data[symbol] = cleaned_data
                                
                                self.collection_stats['successful_symbols'].append(symbol)
                                self.collection_stats['total_records_collected'] += len(cleaned_data)
                                
                                logger.info(f"Successfully collected and validated data for {symbol}: {len(cleaned_data)} records")
                                break  # Success, exit retry loop
                            else:
                                logger.warning(f"Data validation failed for {symbol}")
                                if attempt == MAX_RETRIES - 1:
                                    self.collection_stats['failed_symbols'].append(symbol)
                        else:
                            logger.warning(f"Missing required columns for {symbol}")
                            if attempt == MAX_RETRIES - 1:
                                self.collection_stats['failed_symbols'].append(symbol)
                    else:
                        logger.warning(f"No data returned for {symbol}")
                        if attempt == MAX_RETRIES - 1:
                            self.collection_stats['failed_symbols'].append(symbol)
                
                except Exception as e:
                    logger.error(f"Error fetching data for {symbol} (attempt {attempt + 1}): {str(e)}")
                    if attempt == MAX_RETRIES - 1:
                        self.collection_stats['failed_symbols'].append(symbol)
                    else:
                        time.sleep(RETRY_DELAY)
                        continue
                
                # Add delay between requests
                time.sleep(YFINANCE_DELAY)
        
        logger.info(f"yfinance data collection completed. Success: {len(self.collection_stats['successful_symbols'])}, Failed: {len(self.collection_stats['failed_symbols'])}")
        return self.yfinance_data
    
    def collect_twitter_data_with_retry(self, queries: List[str] = None, 
                                      tweet_count: int = None, 
                                      api_credentials: Dict = None) -> pd.DataFrame:
        """
        Collect Twitter data with retry mechanism
        
        Args:
            queries (list): List of search queries
            tweet_count (int): Number of tweets to fetch per query
            api_credentials (dict): Twitter API credentials
        
        Returns:
            DataFrame: Collected tweets data
        """
        if queries is None:
            queries = TWITTER_QUERIES
        
        if tweet_count is None:
            tweet_count = DEFAULT_TWEET_COUNT
        
        if api_credentials is None:
            logger.warning("Twitter API credentials not provided. Skipping Twitter data collection.")
            return pd.DataFrame()
        
        logger.info(f"Starting Twitter data collection for {len(queries)} queries")
        
        try:
            # Import tweepy here to handle import errors gracefully
            try:
                import tweepy
            except ImportError:
                logger.error("tweepy not available. Skipping Twitter data collection.")
                return pd.DataFrame()
            
            # Authenticate with Twitter API
            auth = tweepy.OAuthHandler(
                api_credentials['consumer_key'], 
                api_credentials['consumer_secret']
            )
            auth.set_access_token(
                api_credentials['access_token'], 
                api_credentials['access_token_secret']
            )
            
            api = tweepy.API(auth, wait_on_rate_limit=True)
            
            all_tweets = []
            
            for query in queries:
                for attempt in range(MAX_RETRIES):
                    try:
                        logger.info(f"Fetching tweets for query: {query} (attempt {attempt + 1})")
                        
                        # Search tweets
                        tweets = tweepy.Cursor(
                            api.search_tweets,
                            q=query,
                            lang='en',
                            tweet_mode='extended'
                        ).items(tweet_count)
                        
                        query_tweets = []
                        for tweet in tweets:
                            tweet_data = {
                                'query': query,
                                'text': tweet.full_text if hasattr(tweet, 'full_text') else tweet.text,
                                'created_at': tweet.created_at,
                                'user': tweet.user.screen_name,
                                'user_followers': tweet.user.followers_count,
                                'retweet_count': tweet.retweet_count,
                                'favorite_count': tweet.favorite_count,
                                'tweet_id': tweet.id
                            }
                            query_tweets.append(tweet_data)
                        
                        if query_tweets:
                            all_tweets.extend(query_tweets)
                            logger.info(f"Collected {len(query_tweets)} tweets for {query}")
                            break  # Success, exit retry loop
                        else:
                            logger.warning(f"No tweets collected for query: {query}")
                            break
                    
                    except Exception as e:
                        logger.error(f"Error fetching tweets for query {query} (attempt {attempt + 1}): {str(e)}")
                        if attempt == MAX_RETRIES - 1:
                            continue
                        else:
                            time.sleep(RETRY_DELAY)
                            continue
                
                # Add delay between queries
                time.sleep(TWITTER_DELAY)
            
            if all_tweets:
                # Convert to DataFrame
                self.tweets_data = pd.DataFrame(all_tweets)
                
                # Convert created_at to datetime if it's not already
                self.tweets_data['created_at'] = pd.to_datetime(self.tweets_data['created_at'])
                
                # Sort by creation date
                self.tweets_data = self.tweets_data.sort_values('created_at', ascending=False).reset_index(drop=True)
                
                self.collection_stats['total_records_collected'] += len(self.tweets_data)
                logger.info(f"Successfully collected {len(self.tweets_data)} total tweets")
            else:
                logger.warning("No tweets collected")
        
        except Exception as e:
            logger.error(f"Error in Twitter authentication or data collection: {str(e)}")
        
        return self.tweets_data
    
    def run_complete_pipeline(self, start_date: str = None, end_date: str = None, 
                             tweet_count: int = None, api_credentials: Dict = None,
                             save_to_file: bool = True, output_dir: str = 'data_output') -> Dict:
        """
        Run the complete enhanced data collection pipeline
        
        Args:
            start_date (str): Start date for historical data
            end_date (str): End date for historical data
            tweet_count (int): Number of tweets to fetch per query
            api_credentials (dict): Twitter API credentials
            save_to_file (bool): Whether to save data to files
            output_dir (str): Output directory for saved files
        
        Returns:
            dict: Combined data dictionary with comprehensive statistics
        """
        self.collection_stats['start_time'] = datetime.now()
        
        logger.info("Starting Enhanced Data Collection Pipeline...")
        logger.info(f"Date range: {start_date or 'Default'} to {end_date or 'Today'}")
        
        # Collect NSE data
        logger.info("\n1. Collecting NSE data...")
        self.collect_nse_data_with_retry(start_date=start_date, end_date=end_date)
        
        # Collect yfinance data
        logger.info("\n2. Collecting yfinance data...")
        self.collect_yfinance_data_with_retry(start_date=start_date, end_date=end_date)
        
        # Collect Twitter data
        logger.info("\n3. Collecting Twitter data...")
        self.collect_twitter_data_with_retry(
            queries=TWITTER_QUERIES, 
            tweet_count=tweet_count,
            api_credentials=api_credentials
        )
        
        # Align all data dates
        logger.info("\n4. Aligning data dates...")
        combined_data = {
            "nse_data": self.nse_data,
            "yfinance_data": self.yfinance_data,
            "tweets_data": self.tweets_data
        }
        
        aligned_data = align_data_dates(combined_data, start_date, end_date)
        
        # Save to files if requested
        if save_to_file:
            logger.info("\n5. Saving data to files...")
            saved_files = save_data_to_files(aligned_data, output_dir)
            logger.info(f"Saved {len(saved_files)} files to {output_dir}")
        
        # Generate comprehensive summary
        logger.info("\n6. Generating data summary...")
        summary = generate_data_summary(aligned_data)
        
        # Update collection stats
        self.collection_stats['end_time'] = datetime.now()
        self.collection_stats['duration'] = self.collection_stats['end_time'] - self.collection_stats['start_time']
        
        # Add summary to combined data
        aligned_data['collection_stats'] = self.collection_stats
        aligned_data['data_summary'] = summary
        
        logger.info("Enhanced Data Collection Pipeline Completed!")
        logger.info(f"Total records collected: {self.collection_stats['total_records_collected']}")
        logger.info(f"Duration: {self.collection_stats['duration']}")
        
        return aligned_data


def main():
    """
    Main function to demonstrate the enhanced data collection pipeline
    """
    # Example usage
    collector = EnhancedDataCollector()
    
    # Note: You'll need to provide your own Twitter API credentials
    twitter_credentials = {
        'consumer_key': 'YOUR_CONSUMER_KEY',
        'consumer_secret': 'YOUR_CONSUMER_SECRET',
        'access_token': 'YOUR_ACCESS_TOKEN',
        'access_token_secret': 'YOUR_ACCESS_TOKEN_SECRET'
    }
    
    try:
        # Run the enhanced pipeline
        combined_data = collector.run_complete_pipeline(
            start_date='2023-01-01',
            end_date='2024-01-01',
            tweet_count=50,
            api_credentials=twitter_credentials,
            save_to_file=True,
            output_dir='enhanced_data_output'
        )
        
        # Print comprehensive summary
        if 'data_summary' in combined_data:
            print_data_summary(combined_data['data_summary'])
        
        # Access the data
        print("\nAccessing collected data:")
        print(f"NSE symbols available: {list(combined_data['nse_data'].keys())}")
        print(f"yFinance symbols available: {list(combined_data['yfinance_data'].keys())}")
        print(f"Twitter data shape: {combined_data['tweets_data'].shape}")
        
        # Print collection statistics
        if 'collection_stats' in combined_data:
            stats = combined_data['collection_stats']
            print(f"\nCollection Statistics:")
            print(f"Successful symbols: {len(stats['successful_symbols'])}")
            print(f"Failed symbols: {len(stats['failed_symbols'])}")
            print(f"Total records: {stats['total_records_collected']}")
            print(f"Duration: {stats['duration']}")
        
    except Exception as e:
        logger.error(f"Error running enhanced pipeline: {str(e)}")
        print(f"Error running pipeline: {str(e)}")
        print("Please check your API credentials and internet connection.")


if __name__ == "__main__":
    main()
