"""
Hybrid Deep Learning Stock Market Forecasting Framework - Data Collection Pipeline
Data collection module for Indian market analysis
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# NSE data collection
try:
    from nsepy import get_history
    from nsepy.derivatives import get_expiry_date
    NSEPY_AVAILABLE = True
except ImportError:
    print("Warning: nsepy not available. Install with: pip install nsepy")
    NSEPY_AVAILABLE = False

# Yahoo Finance data collection
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    print("Warning: yfinance not available. Install with: pip install yfinance")
    YFINANCE_AVAILABLE = False

# Twitter data collection
try:
    import tweepy
    TWEEPY_AVAILABLE = True
except ImportError:
    print("Warning: tweepy not available. Install with: pip install tweepy")
    TWEEPY_AVAILABLE = False

# Configuration
NSE_SYMBOLS = ['NIFTY 50', 'RELIANCE', 'TCS', 'HDFC', 'INFY', 'ICICIBANK']
YFINANCE_SYMBOLS = ['^DJI', '^GSPC', 'USDINR=X', '^NSEI', '^BSESN']
TWITTER_QUERIES = ['NIFTY', 'Reliance', 'TCS', 'HDFC', 'Sensex', 'NSE']


def collect_nse_data(symbols=None, start_date=None, end_date=None):
    """
    Collect historical stock data from NSE using nsepy
    
    Args:
        symbols (list): List of NSE symbols to fetch
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
    
    Returns:
        dict: Dictionary with symbol as key and DataFrame as value
    """
    if not NSEPY_AVAILABLE:
        print("nsepy not available. Skipping NSE data collection.")
        return {}
    
    if symbols is None:
        symbols = NSE_SYMBOLS
    
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    # Convert string dates to datetime objects for nsepy
    start_dt = datetime.strptime(start_date, '%Y-%m-%d')
    end_dt = datetime.strptime(end_date, '%Y-%m-%d')
    
    nse_data = {}
    
    for symbol in symbols:
        try:
            print(f"Fetching NSE data for {symbol}...")
            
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
                    
                    nse_data[symbol] = data
                    print(f"Successfully collected data for {symbol}: {len(data)} records")
                else:
                    print(f"Missing required columns for {symbol}")
            else:
                print(f"No data returned for {symbol}")
                
        except Exception as e:
            print(f"Error fetching data for {symbol}: {str(e)}")
            continue
    
    return nse_data


def collect_yfinance_data(symbols=None, start_date=None, end_date=None):
    """
    Collect global financial data using yfinance
    
    Args:
        symbols (list): List of yfinance symbols to fetch
        start_date (str): Start date in 'YYYY-MM-DD' format
        end_date (str): End date in 'YYYY-MM-DD' format
    
    Returns:
        dict: Dictionary with symbol as key and DataFrame as value
    """
    if not YFINANCE_AVAILABLE:
        print("yfinance not available. Skipping yfinance data collection.")
        return {}
    
    if symbols is None:
        symbols = YFINANCE_SYMBOLS
    
    if start_date is None:
        start_date = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
    
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    yfinance_data = {}
    
    for symbol in symbols:
        try:
            print(f"Fetching yfinance data for {symbol}...")
            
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
                    
                    yfinance_data[symbol] = data
                    print(f"Successfully collected data for {symbol}: {len(data)} records")
                else:
                    print(f"Missing required columns for {symbol}")
            else:
                print(f"No data returned for {symbol}")
                
        except Exception as e:
            print(f"Error fetching data for {symbol}: {str(e)}")
            continue
    
    return yfinance_data


def collect_twitter_data(queries=None, tweet_count=100, api_credentials=None):
    """
    Collect Twitter sentiment data using tweepy
    
    Args:
        queries (list): List of search queries
        tweet_count (int): Number of tweets to fetch per query
        api_credentials (dict): Twitter API credentials
    
    Returns:
        DataFrame: Combined tweets data
    """
    if not TWEEPY_AVAILABLE:
        print("tweepy not available. Skipping Twitter data collection.")
        return pd.DataFrame()
    
    if queries is None:
        queries = TWITTER_QUERIES
    
    if api_credentials is None:
        print("Twitter API credentials not provided. Skipping Twitter data collection.")
        return pd.DataFrame()
    
    try:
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
            try:
                print(f"Fetching tweets for query: {query}")
                
                # Search tweets
                tweets = tweepy.Cursor(
                    api.search_tweets,
                    q=query,
                    lang='en',
                    tweet_mode='extended'
                ).items(tweet_count)
                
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
                    all_tweets.append(tweet_data)
                
                print(f"Collected {len([t for t in all_tweets if t['query'] == query])} tweets for {query}")
                
            except Exception as e:
                print(f"Error fetching tweets for query {query}: {str(e)}")
                continue
        
        if all_tweets:
            # Convert to DataFrame
            tweets_df = pd.DataFrame(all_tweets)
            
            # Convert created_at to datetime if it's not already
            tweets_df['created_at'] = pd.to_datetime(tweets_df['created_at'])
            
            # Sort by creation date
            tweets_df = tweets_df.sort_values('created_at', ascending=False).reset_index(drop=True)
            
            print(f"Successfully collected {len(tweets_df)} total tweets")
            return tweets_df
        else:
            print("No tweets collected")
            return pd.DataFrame()
            
    except Exception as e:
        print(f"Error in Twitter authentication or data collection: {str(e)}")
        return pd.DataFrame()


def combine_all_data(nse_data, yfinance_data, tweets_data):
    """
    Combine all collected data into a single dictionary
    
    Args:
        nse_data (dict): NSE stock data
        yfinance_data (dict): yfinance data
        tweets_data (DataFrame): Twitter data
    
    Returns:
        dict: Combined data dictionary
    """
    combined_data = {
        "nse_data": nse_data,
        "yfinance_data": yfinance_data,
        "tweets_data": tweets_data
    }
    
    # Print summary
    print("\n" + "="*50)
    print("DATA COLLECTION SUMMARY")
    print("="*50)
    
    print(f"NSE Data: {len(nse_data)} symbols")
    for symbol, data in nse_data.items():
        print(f"  - {symbol}: {len(data)} records")
    
    print(f"\nyFinance Data: {len(yfinance_data)} symbols")
    for symbol, data in yfinance_data.items():
        print(f"  - {symbol}: {len(data)} records")
    
    print(f"\nTwitter Data: {len(tweets_data)} tweets")
    if not tweets_data.empty:
        print(f"  - Queries: {tweets_data['query'].unique()}")
        print(f"  - Date range: {tweets_data['created_at'].min()} to {tweets_data['created_at'].max()}")
    
    print("="*50)
    
    return combined_data


def main_data_collection_pipeline(start_date=None, end_date=None, tweet_count=100, 
                                api_credentials=None, save_to_file=True):
    """
    Main function to run the complete data collection pipeline
    
    Args:
        start_date (str): Start date for historical data
        end_date (str): End date for historical data
        tweet_count (int): Number of tweets to fetch per query
        api_credentials (dict): Twitter API credentials
        save_to_file (bool): Whether to save data to CSV files
    
    Returns:
        dict: Combined data dictionary
    """
    print("Starting Data Collection Pipeline...")
    print(f"Date range: {start_date or 'Last 365 days'} to {end_date or 'Today'}")
    
    # Collect NSE data
    print("\n1. Collecting NSE data...")
    nse_data = collect_nse_data(start_date=start_date, end_date=end_date)
    
    # Collect yfinance data
    print("\n2. Collecting yfinance data...")
    yfinance_data = collect_yfinance_data(start_date=start_date, end_date=end_date)
    
    # Collect Twitter data
    print("\n3. Collecting Twitter data...")
    tweets_data = collect_twitter_data(
        queries=TWITTER_QUERIES, 
        tweet_count=tweet_count,
        api_credentials=api_credentials
    )
    
    # Combine all data
    print("\n4. Combining all data...")
    combined_data = combine_all_data(nse_data, yfinance_data, tweets_data)
    
    # Save to files if requested
    if save_to_file:
        print("\n5. Saving data to files...")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Save NSE data
        for symbol, data in nse_data.items():
            filename = f"nse_{symbol.replace(' ', '_').replace('^', '')}_{timestamp}.csv"
            data.to_csv(filename, index=False)
            print(f"  - Saved {filename}")
        
        # Save yfinance data
        for symbol, data in yfinance_data.items():
            filename = f"yfinance_{symbol.replace('^', '').replace('=', '_')}_{timestamp}.csv"
            data.to_csv(filename, index=False)
            print(f"  - Saved {filename}")
        
        # Save Twitter data
        if not tweets_data.empty:
            filename = f"tweets_{timestamp}.csv"
            tweets_data.to_csv(filename, index=False)
            print(f"  - Saved {filename}")
    
    print("\nData Collection Pipeline Completed!")
    return combined_data


if __name__ == "__main__":
    # Example usage
    # Note: You'll need to provide your own Twitter API credentials
    twitter_credentials = {
        'consumer_key': 'YOUR_CONSUMER_KEY',
        'consumer_secret': 'YOUR_CONSUMER_SECRET',
        'access_token': 'YOUR_ACCESS_TOKEN',
        'access_token_secret': 'YOUR_ACCESS_TOKEN_SECRET'
    }
    
    # Run the pipeline (without Twitter if credentials not provided)
    try:
        combined_data = main_data_collection_pipeline(
            start_date='2023-01-01',
            end_date='2024-01-01',
            tweet_count=50,
            api_credentials=twitter_credentials,
            save_to_file=True
        )
        
        # Access the data
        print("\nAccessing collected data:")
        print(f"NSE symbols available: {list(combined_data['nse_data'].keys())}")
        print(f"yFinance symbols available: {list(combined_data['yfinance_data'].keys())}")
        print(f"Twitter data shape: {combined_data['tweets_data'].shape}")
        
    except Exception as e:
        print(f"Error running pipeline: {str(e)}")
        print("Please check your API credentials and internet connection.")
