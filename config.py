"""
Configuration file for the Stock Market Forecasting Framework
Centralized settings for data collection and analysis
"""

# NSE Symbols to collect data for
NSE_SYMBOLS = [
    'NIFTY 50',      # NIFTY 50 Index
    'RELIANCE',      # Reliance Industries
    'TCS',           # Tata Consultancy Services
    'HDFC',          # HDFC Bank
    'INFY',          # Infosys
    'ICICIBANK',     # ICICI Bank
    'HINDUNILVR',    # Hindustan Unilever
    'ITC',           # ITC Limited
    'SBIN',          # State Bank of India
    'BHARTIARTL'     # Bharti Airtel
]

# yFinance Symbols for global markets
YFINANCE_SYMBOLS = [
    '^DJI',          # Dow Jones Industrial Average
    '^GSPC',         # S&P 500
    '^IXIC',         # NASDAQ Composite
    'USDINR=X',      # USD/INR Exchange Rate
    '^NSEI',         # NIFTY 50 (alternative source)
    '^BSESN',        # BSE SENSEX
    '^FTSE',         # FTSE 100
    '^N225',         # Nikkei 225
    'GC=F',          # Gold Futures
    'CL=F'           # Crude Oil Futures
]

# Twitter search queries for sentiment analysis
TWITTER_QUERIES = [
    'NIFTY',
    'Reliance',
    'TCS',
    'HDFC',
    'Sensex',
    'NSE',
    'BSE',
    'Indian stocks',
    'Indian market',
    'Bombay Stock Exchange'
]

# Data collection settings
DEFAULT_START_DATE = '2023-01-01'  # Default start date for historical data
DEFAULT_END_DATE = None             # None means today
DEFAULT_TWEET_COUNT = 100           # Number of tweets to fetch per query

# File output settings
SAVE_TO_CSV = True                 # Whether to save data to CSV files
OUTPUT_DIRECTORY = 'data_output'    # Directory to save output files
TIMESTAMP_FORMAT = '%Y%m%d_%H%M%S' # Format for timestamp in filenames

# API Rate limiting settings
NSE_DELAY = 1                      # Delay between NSE requests (seconds)
YFINANCE_DELAY = 0.5               # Delay between yfinance requests (seconds)
TWITTER_DELAY = 1                  # Delay between Twitter requests (seconds)

# Data validation settings
MIN_DATA_POINTS = 100              # Minimum data points required for each symbol
REQUIRED_COLUMNS = ['OPEN', 'HIGH', 'LOW', 'CLOSE', 'VOLUME']

# Error handling settings
MAX_RETRIES = 3                    # Maximum retries for failed requests
RETRY_DELAY = 5                    # Delay between retries (seconds)
SKIP_FAILED_SYMBOLS = True         # Whether to continue if some symbols fail

# Logging settings
LOG_LEVEL = 'INFO'                 # Logging level (DEBUG, INFO, WARNING, ERROR)
LOG_TO_FILE = True                 # Whether to log to file
LOG_FILE = 'data_collection.log'   # Log file name
