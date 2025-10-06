#!/usr/bin/env python3
"""
Sentiment Analysis Utilities
Provides text preprocessing, model loading, and embedding extraction functions
"""

import re
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional, Union
from datetime import datetime, date
import warnings
warnings.filterwarnings('ignore')

# Optional imports with fallbacks
try:
    import torch
    from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers not available. Install with: pip install transformers torch")

try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False
    print("⚠️ VADER not available. Install with: pip install vaderSentiment")

try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("⚠️ Scikit-learn not available. Install with: pip install scikit-learn")

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextPreprocessor:
    """Text preprocessing utilities for sentiment analysis."""
    
    def __init__(self, min_length: int = 15):
        """
        Initialize text preprocessor.
        
        Args:
            min_length: Minimum text length to keep
        """
        self.min_length = min_length
        self.url_pattern = re.compile(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+')
        self.mention_pattern = re.compile(r'@\w+')
        self.hashtag_pattern = re.compile(r'#\w+')
        self.html_pattern = re.compile(r'<[^>]+>')
        
    def clean_text(self, text: str) -> str:
        """
        Clean text for sentiment analysis.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = self.url_pattern.sub('', text)
        
        # Remove mentions and hashtags
        text = self.mention_pattern.sub('', text)
        text = self.hashtag_pattern.sub('', text)
        
        # Remove HTML tags
        text = self.html_pattern.sub('', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_texts(self, texts: List[str]) -> List[str]:
        """
        Preprocess a list of texts.
        
        Args:
            texts: List of raw texts
            
        Returns:
            List of cleaned texts
        """
        cleaned_texts = []
        for text in texts:
            cleaned = self.clean_text(text)
            if len(cleaned) >= self.min_length:
                cleaned_texts.append(cleaned)
        
        # Remove duplicates while preserving order
        seen = set()
        unique_texts = []
        for text in cleaned_texts:
            if text not in seen:
                seen.add(text)
                unique_texts.append(text)
        
        logger.info(f"Preprocessed {len(texts)} texts -> {len(cleaned_texts)} valid texts -> {len(unique_texts)} unique texts")
        logger.info(f"Sample cleaned texts: {unique_texts[:3] if unique_texts else 'None'}")
        return unique_texts
    
    def preprocess_texts_with_indices(self, texts: List[str]) -> List[int]:
        """
        Preprocess texts and return indices of valid texts.
        
        Args:
            texts: List of raw texts
            
        Returns:
            List of indices of valid texts
        """
        valid_indices = []
        for i, text in enumerate(texts):
            cleaned = self.clean_text(text)
            if len(cleaned) >= self.min_length:
                valid_indices.append(i)
        
        logger.info(f"Found {len(valid_indices)} valid text indices out of {len(texts)} texts")
        return valid_indices

class SentimentModel:
    """Sentiment analysis model wrapper with fallback support."""
    
    def __init__(self, model_name: str = 'finbert', device: str = 'auto'):
        """
        Initialize sentiment model.
        
        Args:
            model_name: Model to use ('finbert', 'bert', 'vader')
            device: Device to use ('auto', 'cpu', 'cuda')
        """
        self.model_name = model_name.lower()
        self.device = self._setup_device(device)
        self.model = None
        self.tokenizer = None
        self.vader_analyzer = None
        
        self._load_model()
    
    def _setup_device(self, device: str) -> str:
        """Setup device for model inference."""
        if device == 'auto':
            if TRANSFORMERS_AVAILABLE and torch.cuda.is_available():
                return 'cuda'
            else:
                return 'cpu'
        return device
    
    def _load_model(self):
        """Load the specified sentiment model."""
        if self.model_name == 'vader':
            self._load_vader()
        elif self.model_name in ['finbert', 'bert']:
            self._load_transformer_model()
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
    
    def _load_vader(self):
        """Load VADER sentiment analyzer."""
        if not VADER_AVAILABLE:
            raise ImportError("VADER not available. Install with: pip install vaderSentiment")
        
        self.vader_analyzer = SentimentIntensityAnalyzer()
        logger.info("✅ VADER sentiment analyzer loaded")
    
    def _load_transformer_model(self):
        """Load transformer-based sentiment model."""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers not available. Install with: pip install transformers torch")
        
        try:
            # Try FinBERT first
            if self.model_name == 'finbert':
                model_path = 'ProsusAI/finbert'
                logger.info(f"Loading FinBERT from {model_path}...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_path)
                self.embedding_model = AutoModel.from_pretrained(model_path)
            else:
                # Fallback to BERT
                model_path = 'bert-base-uncased'
                logger.info(f"Loading BERT from {model_path}...")
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained('nlptown/bert-base-multilingual-uncased-sentiment')
                self.embedding_model = AutoModel.from_pretrained(model_path)
            
            # Move to device
            if self.device == 'cuda':
                self.model = self.model.cuda()
                self.embedding_model = self.embedding_model.cuda()
            
            self.model.eval()
            self.embedding_model.eval()
            
            logger.info(f"✅ {self.model_name.upper()} model loaded on {self.device}")
            
        except Exception as e:
            logger.error(f"Failed to load {self.model_name}: {e}")
            if self.model_name == 'finbert':
                logger.info("Falling back to BERT...")
                self.model_name = 'bert'
                self._load_transformer_model()
            else:
                raise
    
    def predict_sentiment(self, texts: List[str], batch_size: int = 16) -> Tuple[List[float], List[np.ndarray]]:
        """
        Predict sentiment for a list of texts.
        
        Args:
            texts: List of texts to analyze
            batch_size: Batch size for inference
            
        Returns:
            Tuple of (polarity_scores, embeddings)
        """
        if self.model_name == 'vader':
            return self._predict_vader(texts)
        else:
            return self._predict_transformer(texts, batch_size)
    
    def _predict_vader(self, texts: List[str]) -> Tuple[List[float], List[np.ndarray]]:
        """Predict sentiment using VADER."""
        polarity_scores = []
        embeddings = []
        
        for text in texts:
            scores = self.vader_analyzer.polarity_scores(text)
            polarity = scores['compound']  # Range: -1 to 1
            polarity_scores.append(polarity)
            
            # VADER doesn't provide embeddings, return zeros
            embeddings.append(np.zeros(768))
        
        return polarity_scores, embeddings
    
    def _predict_transformer(self, texts: List[str], batch_size: int) -> Tuple[List[float], List[np.ndarray]]:
        """Predict sentiment using transformer model."""
        polarity_scores = []
        embeddings = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            )
            
            if self.device == 'cuda':
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            with torch.no_grad():
                # Get sentiment predictions
                outputs = self.model(**inputs)
                sentiment_probs = torch.softmax(outputs.logits, dim=-1)
                
                # Get embeddings
                embedding_outputs = self.embedding_model(**inputs)
                batch_embeddings = embedding_outputs.last_hidden_state[:, 0, :].cpu().numpy()  # [CLS] token
                
                # Convert to polarity scores
                for probs in sentiment_probs:
                    probs_cpu = probs.cpu().numpy()
                    if len(probs_cpu) >= 3:  # positive, neutral, negative
                        polarity = probs_cpu[0] - probs_cpu[2]  # positive - negative
                    else:
                        polarity = probs_cpu[0] - probs_cpu[1] if len(probs_cpu) == 2 else 0.0
                    polarity_scores.append(polarity)
                
                embeddings.extend(batch_embeddings)
        
        return polarity_scores, embeddings

class SentimentAggregator:
    """Aggregate sentiment scores and embeddings by date."""
    
    def __init__(self):
        """Initialize sentiment aggregator."""
        pass
    
    def aggregate_by_date(self, 
                         df: pd.DataFrame, 
                         date_col: str = 'datetime',
                         text_col: str = 'text',
                         polarity_col: str = 'polarity',
                         embedding_col: str = 'embedding',
                         engagement_cols: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Aggregate sentiment data by date.
        
        Args:
            df: DataFrame with sentiment data
            date_col: Name of date column
            text_col: Name of text column
            polarity_col: Name of polarity column
            embedding_col: Name of embedding column
            engagement_cols: List of engagement column names
            
        Returns:
            Aggregated DataFrame with Date index
        """
        # Convert date column to datetime and extract date
        df[date_col] = pd.to_datetime(df[date_col])
        df['Date'] = df[date_col].dt.date
        
        logger.info(f"Processing {len(df)} records with dates from {df['Date'].min()} to {df['Date'].max()}")
        logger.info(f"Unique dates: {df['Date'].nunique()}")
        
        # Group by date and aggregate
        agg_dict = {
            text_col: 'count',  # Count of texts
            polarity_col: ['mean', 'std']  # Polarity statistics
        }
        
        # Add engagement aggregations if available
        if engagement_cols:
            for col in engagement_cols:
                if col in df.columns:
                    agg_dict[col] = ['mean', 'sum']
        
        logger.info(f"Aggregation dictionary: {agg_dict}")
        
        # Aggregate
        daily_agg = df.groupby('Date').agg(agg_dict)
        
        logger.info(f"Daily aggregation shape: {daily_agg.shape}")
        logger.info(f"Daily aggregation columns: {daily_agg.columns.tolist()}")
        
        # Flatten column names
        daily_agg.columns = ['_'.join(col).strip() for col in daily_agg.columns]
        daily_agg = daily_agg.rename(columns={f'{text_col}_count': 'count_texts'})
        
        logger.info(f"After flattening columns: {daily_agg.columns.tolist()}")
        
        # Aggregate embeddings (average)
        embedding_agg = df.groupby('Date')[embedding_col].apply(
            lambda x: np.mean([emb for emb in x if isinstance(emb, np.ndarray)], axis=0)
        )
        
        # Create final DataFrame
        result_df = daily_agg.copy()
        result_df['embedding'] = embedding_agg
        
        # Fill missing values
        result_df = result_df.fillna(0)
        
        logger.info(f"Aggregated sentiment data for {len(result_df)} dates")
        logger.info(f"Final result columns: {result_df.columns.tolist()}")
        logger.info(f"Sample result: {result_df.head()}")
        return result_df
    
    def align_with_master_dataset(self, 
                                 sentiment_df: pd.DataFrame,
                                 master_df: pd.DataFrame,
                                 forward_fill_days: int = 2) -> pd.DataFrame:
        """
        Align sentiment data with master dataset.
        
        Args:
            sentiment_df: Sentiment DataFrame with Date index
            master_df: Master dataset DataFrame with Date index
            forward_fill_days: Number of days to forward fill missing sentiment
            
        Returns:
            Merged DataFrame
        """
        # Ensure Date index
        if 'Date' not in sentiment_df.index.names:
            sentiment_df = sentiment_df.set_index('Date')
        
        if 'Date' not in master_df.index.names:
            master_df = master_df.set_index('Date')
        
        # Merge with left join on master dataset
        merged_df = master_df.join(sentiment_df, how='left')
        
        # Forward fill sentiment features for specified days
        sentiment_cols = [col for col in merged_df.columns if col.startswith(('count_', 'polarity_', 'embedding'))]
        
        for col in sentiment_cols:
            if col != 'embedding':
                merged_df[col] = merged_df[col].fillna(method='ffill', limit=forward_fill_days)
            else:
                # For embeddings, fill with zeros
                merged_df[col] = merged_df[col].fillna(0)
        
        # Set count to 0 for missing days
        if 'count_texts' in merged_df.columns:
            merged_df['count_texts'] = merged_df['count_texts'].fillna(0)
        
        logger.info(f"Merged sentiment data with master dataset: {len(merged_df)} rows")
        return merged_df

class EmbeddingReducer:
    """Reduce embedding dimensions using PCA."""
    
    def __init__(self, n_components: int = 64):
        """
        Initialize embedding reducer.
        
        Args:
            n_components: Number of PCA components
        """
        self.n_components = n_components
        self.pca = None
        self.scaler = None
        self.fitted = False
    
    def fit(self, embeddings: List[np.ndarray]):
        """
        Fit PCA on embeddings.
        
        Args:
            embeddings: List of embedding arrays
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("Scikit-learn not available for PCA")
        
        # Stack embeddings
        X = np.vstack([emb for emb in embeddings if isinstance(emb, np.ndarray)])
        
        # Adjust n_components if it exceeds the number of samples
        max_components = min(X.shape[0], X.shape[1])
        if self.n_components > max_components:
            logger.warning(f"Requested {self.n_components} components but only {max_components} available. Adjusting to {max_components}.")
            self.n_components = max_components
        
        # Standardize
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        # Fit PCA
        self.pca = PCA(n_components=self.n_components)
        self.pca.fit(X_scaled)
        
        self.fitted = True
        logger.info(f"Fitted PCA with {self.n_components} components")
    
    def transform(self, embeddings: List[np.ndarray]) -> List[np.ndarray]:
        """
        Transform embeddings using fitted PCA.
        
        Args:
            embeddings: List of embedding arrays
            
        Returns:
            List of reduced embeddings
        """
        if not self.fitted:
            raise ValueError("PCA not fitted. Call fit() first.")
        
        reduced_embeddings = []
        for emb in embeddings:
            if isinstance(emb, np.ndarray):
                emb_scaled = self.scaler.transform(emb.reshape(1, -1))
                emb_reduced = self.pca.transform(emb_scaled)
                reduced_embeddings.append(emb_reduced.flatten())
            else:
                reduced_embeddings.append(np.zeros(self.n_components))
        
        return reduced_embeddings
    
    def save(self, filepath: str):
        """Save fitted PCA and scaler."""
        if not self.fitted:
            raise ValueError("PCA not fitted. Call fit() first.")
        
        import joblib
        joblib.dump({
            'pca': self.pca,
            'scaler': self.scaler,
            'n_components': self.n_components
        }, filepath)
        logger.info(f"Saved PCA model to {filepath}")
    
    def load(self, filepath: str):
        """Load fitted PCA and scaler."""
        import joblib
        model_data = joblib.load(filepath)
        self.pca = model_data['pca']
        self.scaler = model_data['scaler']
        self.n_components = model_data['n_components']
        self.fitted = True
        logger.info(f"Loaded PCA model from {filepath}")

def validate_text_data(df: pd.DataFrame, 
                      required_cols: List[str] = ['datetime', 'text']) -> bool:
    """
    Validate text data format.
    
    Args:
        df: DataFrame to validate
        required_cols: List of required column names
        
    Returns:
        True if valid, False otherwise
    """
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        logger.error(f"Missing required columns: {missing_cols}")
        return False
    
    if df.empty:
        logger.error("DataFrame is empty")
        return False
    
    logger.info(f"✅ Text data validation passed: {len(df)} rows, {len(df.columns)} columns")
    return True

def create_sample_text_data(n_samples: int = 100) -> pd.DataFrame:
    """
    Create sample text data for testing.
    
    Args:
        n_samples: Number of samples to create
        
    Returns:
        Sample DataFrame
    """
    import random
    from datetime import datetime, timedelta
    
    # Sample financial texts
    positive_texts = [
        "Great earnings report! Stock price soaring to new heights",
        "Strong quarterly results beat expectations significantly",
        "Market rally continues with bullish sentiment",
        "Company announces major expansion plans",
        "Revenue growth exceeds analyst predictions"
    ]
    
    negative_texts = [
        "Market crash fears as volatility spikes",
        "Poor earnings results disappoint investors",
        "Regulatory concerns weigh on stock prices",
        "Economic downturn impacts market performance",
        "Company faces major lawsuit and legal issues"
    ]
    
    neutral_texts = [
        "Market remains stable with minimal changes",
        "Regular trading session with normal volume",
        "Company releases standard quarterly update",
        "No significant market movements today",
        "Standard business operations continue as usual"
    ]
    
    all_texts = positive_texts + negative_texts + neutral_texts
    
    # Generate sample data
    data = []
    base_date = datetime.now() - timedelta(days=30)
    
    for i in range(n_samples):
        data.append({
            'datetime': base_date + timedelta(days=random.randint(0, 30), 
                                            hours=random.randint(9, 16)),
            'text': random.choice(all_texts),
            'source': random.choice(['twitter', 'news', 'reddit']),
            'likes': random.randint(0, 1000),
            'retweets': random.randint(0, 100)
        })
    
    return pd.DataFrame(data)
