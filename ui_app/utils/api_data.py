"""
Live API Data Collection Module for Streamlit App
Collects real-time data from NSEpy, yFinance, and Twitter APIs
"""

import os
import sys
import pandas as pd
import numpy as np
import yfinance as yf
import tweepy
from datetime import datetime, timedelta
import time
import logging
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

try:
    from nsepy import get_history
    NSEPY_AVAILABLE = True
except ImportError:
    NSEPY_AVAILABLE = False
    print("Warning: nsepy not available. NSE data collection will be skipped.")

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LiveDataCollector:
    """Collects live data from multiple APIs for the Streamlit app"""
    
    def __init__(self):
        self.nsepy_available = NSEPY_AVAILABLE
        self.twitter_available = False
        self.setup_twitter_api()
        
    def setup_twitter_api(self):
        """Setup Twitter API credentials (demo credentials)"""
        try:
            # Demo Twitter API credentials
            self.twitter_api = tweepy.Client(
                bearer_token="demo_bearer_token",
                consumer_key="demo_consumer_key",
                consumer_secret="demo_consumer_secret",
                access_token="demo_access_token",
                access_token_secret="demo_access_token_secret",
                wait_on_rate_limit=True
            )
            self.twitter_available = True
            logger.info("Twitter API configured (demo mode)")
        except Exception as e:
            logger.warning(f"Twitter API not available: {e}")
            self.twitter_available = False
    
    def collect_nse_data(self, symbol: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Collect NSE data using nsepy"""
        if not self.nsepy_available:
            logger.warning("NSEpy not available, creating synthetic NSE data")
            return self._create_synthetic_nse_data(symbol, start_date, end_date)
        
        try:
            logger.info(f"Collecting NSE data for {symbol} from {start_date} to {end_date}")
            
            # Convert string dates to datetime
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            
            # Collect NSE data
            nse_data = get_history(
                symbol=symbol,
                start=start_dt,
                end=end_dt
            )
            
            if nse_data.empty:
                logger.warning("No NSE data found, creating synthetic data")
                return self._create_synthetic_nse_data(symbol, start_date, end_date)
            
            # Standardize column names
            nse_data = nse_data.reset_index()
            nse_data.columns = [col.title() for col in nse_data.columns]
            
            # Add source identifier
            nse_data['Source'] = 'NSE'
            
            logger.info(f"NSE data collected: {len(nse_data)} records")
            return nse_data
            
        except Exception as e:
            logger.error(f"Error collecting NSE data: {e}")
            logger.info("Creating synthetic NSE data as fallback")
            return self._create_synthetic_nse_data(symbol, start_date, end_date)
    
    def collect_yfinance_data(self, symbol: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """Collect yFinance data"""
        try:
            logger.info(f"Collecting yFinance data for {symbol} from {start_date} to {end_date}")
            
            # Create ticker object
            ticker = yf.Ticker(symbol)
            
            # Download data
            yf_data = ticker.history(start=start_date, end=end_date)
            
            if yf_data.empty:
                logger.warning("No yFinance data found, creating synthetic data")
                return self._create_synthetic_yfinance_data(symbol, start_date, end_date)
            
            # Reset index and standardize column names
            yf_data = yf_data.reset_index()
            yf_data.columns = [col.title() for col in yf_data.columns]
            
            # Add source identifier
            yf_data['Source'] = 'yFinance'
            
            logger.info(f"yFinance data collected: {len(yf_data)} records")
            return yf_data
            
        except Exception as e:
            logger.error(f"Error collecting yFinance data: {e}")
            logger.info("Creating synthetic yFinance data as fallback")
            return self._create_synthetic_yfinance_data(symbol, start_date, end_date)
    
    def collect_twitter_data(self, query: str, start_date: str, end_date: str, max_tweets: int = 100) -> Optional[pd.DataFrame]:
        """Collect Twitter sentiment data"""
        if not self.twitter_available:
            logger.warning("Twitter API not available, creating synthetic sentiment data")
            return self._create_synthetic_twitter_data(start_date, end_date)
        
        try:
            logger.info(f"Collecting Twitter data for query '{query}' from {start_date} to {end_date}")
            
            # Convert dates
            start_dt = datetime.strptime(start_date, '%Y-%m-%d')
            end_dt = datetime.strptime(end_date, '%Y-%m-%d')
            
            # Collect tweets
            tweets = tweepy.Paginator(
                self.twitter_api.search_recent_tweets,
                query=query,
                max_results=100,
                tweet_fields=['created_at', 'public_metrics', 'context_annotations']
            ).flatten(limit=max_tweets)
            
            if not tweets:
                logger.warning("No Twitter data found, creating synthetic sentiment data")
                return self._create_synthetic_twitter_data(start_date, end_date)
            
            # Process tweets
            tweet_data = []
            for tweet in tweets:
                tweet_data.append({
                    'Date': tweet.created_at.date(),
                    'Text': tweet.text,
                    'Retweet_Count': tweet.public_metrics['retweet_count'],
                    'Like_Count': tweet.public_metrics['like_count'],
                    'Reply_Count': tweet.public_metrics['reply_count']
                })
            
            twitter_df = pd.DataFrame(tweet_data)
            twitter_df['Source'] = 'Twitter'
            
            logger.info(f"Twitter data collected: {len(twitter_df)} tweets")
            return twitter_df
            
        except Exception as e:
            logger.error(f"Error collecting Twitter data: {e}")
            logger.info("Creating synthetic Twitter data as fallback")
            return self._create_synthetic_twitter_data(start_date, end_date)
    
    def _create_synthetic_nse_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Create synthetic NSE data for demonstration"""
        dates = pd.date_range(start_date, end_date, freq='D')
        dates = dates[dates.weekday < 5]  # Skip weekends
        
        np.random.seed(42)
        base_price = 50000 if 'NIFTY' in symbol.upper() else 2500
        
        # Generate realistic price movements
        returns = np.random.normal(0.001, 0.02, len(dates))
        prices = [base_price]
        
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        # Create OHLCV data
        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            open_price = close * (1 + np.random.normal(0, 0.005))
            high = max(open_price, close) * (1 + abs(np.random.normal(0, 0.01)))
            low = min(open_price, close) * (1 - abs(np.random.normal(0, 0.01)))
            volume = np.random.randint(100000, 1000000)
            
            data.append({
                'Date': date,
                'Open': round(open_price, 2),
                'High': round(high, 2),
                'Low': round(low, 2),
                'Close': round(close, 2),
                'Volume': volume,
                'Source': 'NSE_Synthetic'
            })
        
        return pd.DataFrame(data)
    
    def _create_synthetic_yfinance_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """Create synthetic yFinance data for demonstration"""
        dates = pd.date_range(start_date, end_date, freq='D')
        dates = dates[dates.weekday < 5]  # Skip weekends
        
        np.random.seed(42)
        base_price = 150 if 'AAPL' in symbol.upper() else 100
        
        # Generate realistic price movements
        returns = np.random.normal(0.001, 0.02, len(dates))
        prices = [base_price]
        
        for ret in returns[1:]:
            prices.append(prices[-1] * (1 + ret))
        
        # Create OHLCV data
        data = []
        for i, (date, close) in enumerate(zip(dates, prices)):
            open_price = close * (1 + np.random.normal(0, 0.005))
            high = max(open_price, close) * (1 + abs(np.random.normal(0, 0.01)))
            low = min(open_price, close) * (1 - abs(np.random.normal(0, 0.01)))
            volume = np.random.randint(100000, 1000000)
            
            data.append({
                'Date': date,
                'Open': round(open_price, 2),
                'High': round(high, 2),
                'Low': round(low, 2),
                'Close': round(close, 2),
                'Volume': volume,
                'Source': 'yFinance_Synthetic'
            })
        
        return pd.DataFrame(data)
    
    def _create_synthetic_twitter_data(self, start_date: str, end_date: str) -> pd.DataFrame:
        """Create synthetic Twitter sentiment data for demonstration"""
        dates = pd.date_range(start_date, end_date, freq='D')
        dates = dates[dates.weekday < 5]  # Skip weekends
        
        np.random.seed(42)
        
        data = []
        for date in dates:
            # Generate 5-15 tweets per day
            num_tweets = np.random.randint(5, 16)
            
            for _ in range(num_tweets):
                # Generate synthetic sentiment scores
                sentiment = np.random.normal(0, 0.3)  # Centered around 0
                sentiment = max(-1, min(1, sentiment))  # Clamp to [-1, 1]
                
                data.append({
                    'Date': date,
                    'Text': f"Sample tweet about stock market sentiment: {sentiment:.2f}",
                    'Sentiment_Score': round(sentiment, 3),
                    'Retweet_Count': np.random.randint(0, 100),
                    'Like_Count': np.random.randint(0, 500),
                    'Reply_Count': np.random.randint(0, 50),
                    'Source': 'Twitter_Synthetic'
                })
        
        return pd.DataFrame(data)
    
    def collect_all_data(self, symbol: str, start_date: str, end_date: str, 
                        include_nse: bool = True, include_yfinance: bool = True, 
                        include_twitter: bool = True, twitter_query: str = "stock market") -> Dict[str, pd.DataFrame]:
        """Collect data from all available sources"""
        
        results = {}
        
        # Collect NSE data
        if include_nse:
            logger.info("Collecting NSE data...")
            nse_data = self.collect_nse_data(symbol, start_date, end_date)
            if nse_data is not None:
                results['nse'] = nse_data
        
        # Collect yFinance data
        if include_yfinance:
            logger.info("Collecting yFinance data...")
            yf_data = self.collect_yfinance_data(symbol, start_date, end_date)
            if yf_data is not None:
                results['yfinance'] = yf_data
        
        # Collect Twitter data
        if include_twitter:
            logger.info("Collecting Twitter data...")
            twitter_data = self.collect_twitter_data(twitter_query, start_date, end_date)
            if twitter_data is not None:
                results['twitter'] = twitter_data
        
        logger.info(f"Data collection completed. Sources: {list(results.keys())}")
        return results

def main():
    """Test the data collection module"""
    collector = LiveDataCollector()
    
    # Test data collection
    symbol = "NIFTY 50"
    start_date = "2024-01-01"
    end_date = "2024-01-31"
    
    print("Testing live data collection...")
    data = collector.collect_all_data(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        include_nse=True,
        include_yfinance=True,
        include_twitter=True
    )
    
    for source, df in data.items():
        print(f"\n{source.upper()} Data:")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"Sample data:")
        print(df.head())

if __name__ == "__main__":
    main()
