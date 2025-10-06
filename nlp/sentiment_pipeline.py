#!/usr/bin/env python3
"""
Sentiment Analysis Pipeline
Main pipeline for extracting sentiment features and embeddings from text data
"""

import os
import sys
import argparse
import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlp.sentiment_utils import (
    TextPreprocessor, SentimentModel, SentimentAggregator, 
    EmbeddingReducer, validate_text_data, create_sample_text_data
)

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SentimentPipeline:
    """Main sentiment analysis pipeline."""
    
    def __init__(self, 
                 model_name: str = 'finbert',
                 batch_size: int = 16,
                 device: str = 'auto',
                 pca_dims: int = 0,
                 min_text_length: int = 15):
        """
        Initialize sentiment pipeline.
        
        Args:
            model_name: Sentiment model to use ('finbert', 'bert', 'vader')
            batch_size: Batch size for inference
            device: Device to use ('auto', 'cpu', 'cuda')
            pca_dims: PCA dimensions for embeddings (0 = no reduction)
            min_text_length: Minimum text length to process
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.pca_dims = pca_dims
        self.min_text_length = min_text_length
        
        # Initialize components
        self.preprocessor = TextPreprocessor(min_length=min_text_length)
        self.sentiment_model = None
        self.aggregator = SentimentAggregator()
        self.embedding_reducer = None
        
        if pca_dims > 0:
            self.embedding_reducer = EmbeddingReducer(n_components=pca_dims)
        
        logger.info(f"Initialized sentiment pipeline: {model_name}, batch_size={batch_size}, pca_dims={pca_dims}")
    
    def load_text_data(self, texts_csv: Optional[str] = None) -> pd.DataFrame:
        """
        Load text data from CSV or create sample data.
        
        Args:
            texts_csv: Path to texts CSV file
            
        Returns:
            DataFrame with text data
        """
        if texts_csv and os.path.exists(texts_csv):
            logger.info(f"Loading text data from: {texts_csv}")
            df = pd.read_csv(texts_csv)
        else:
            logger.info("No text data provided, creating sample data...")
            df = create_sample_text_data(n_samples=200)
        
        # Validate data
        if not validate_text_data(df):
            raise ValueError("Invalid text data format")
        
        logger.info(f"Loaded {len(df)} text records")
        return df
    
    def process_texts(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Process texts through sentiment analysis pipeline.
        
        Args:
            df: DataFrame with text data
            
        Returns:
            DataFrame with sentiment scores and embeddings
        """
        logger.info("Starting text processing...")
        
        # Initialize sentiment model
        if self.sentiment_model is None:
            self.sentiment_model = SentimentModel(
                model_name=self.model_name,
                device=self.device
            )
        
        # Preprocess texts and get valid indices
        texts = df['text'].tolist()
        valid_indices = self.preprocessor.preprocess_texts_with_indices(texts)
        
        if not valid_indices:
            logger.warning("No valid texts after preprocessing")
            return pd.DataFrame()
        
        # Get valid texts for sentiment analysis
        valid_texts = [texts[i] for i in valid_indices]
        
        # Get sentiment predictions
        logger.info(f"Running sentiment analysis on {len(valid_texts)} texts...")
        polarity_scores, embeddings = self.sentiment_model.predict_sentiment(
            valid_texts, batch_size=self.batch_size
        )
        
        # Create results DataFrame with original structure preserved
        results_df = df.iloc[valid_indices].copy()
        results_df['polarity'] = polarity_scores
        results_df['embedding'] = embeddings
        
        logger.info(f"Processed {len(results_df)} texts with sentiment analysis")
        return results_df
    
    def aggregate_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregate sentiment data by date.
        
        Args:
            df: DataFrame with sentiment data
            
        Returns:
            Aggregated DataFrame with Date index
        """
        logger.info("Aggregating sentiment data by date...")
        
        # Define engagement columns if available
        engagement_cols = []
        for col in ['likes', 'retweets', 'shares', 'comments']:
            if col in df.columns:
                engagement_cols.append(col)
        
        # Aggregate by date
        daily_sentiment = self.aggregator.aggregate_by_date(
            df=df,
            date_col='datetime',
            text_col='text',
            polarity_col='polarity',
            embedding_col='embedding',
            engagement_cols=engagement_cols
        )
        
        logger.info(f"Aggregated sentiment for {len(daily_sentiment)} dates")
        return daily_sentiment
    
    def reduce_embeddings(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Reduce embedding dimensions using PCA.
        
        Args:
            df: DataFrame with embeddings
            
        Returns:
            DataFrame with reduced embeddings
        """
        if self.pca_dims <= 0 or self.embedding_reducer is None:
            return df
        
        logger.info(f"Reducing embeddings to {self.pca_dims} dimensions...")
        
        # Extract embeddings for fitting
        embeddings = df['embedding'].tolist()
        valid_embeddings = [emb for emb in embeddings if isinstance(emb, np.ndarray)]
        
        if not valid_embeddings:
            logger.warning("No valid embeddings found for PCA")
            return df
        
        # Fit PCA
        self.embedding_reducer.fit(valid_embeddings)
        
        # Transform all embeddings
        reduced_embeddings = self.embedding_reducer.transform(embeddings)
        df['embedding'] = reduced_embeddings
        
        logger.info(f"Reduced embeddings to {self.pca_dims} dimensions")
        return df
    
    def save_results(self, 
                    sentiment_df: pd.DataFrame,
                    output_dir: str = 'outputs/sentiment'):
        """
        Save sentiment results to files.
        
        Args:
            sentiment_df: DataFrame with sentiment data
            output_dir: Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Save daily features
        features_path = os.path.join(output_dir, 'sentiment_daily_features.csv')
        sentiment_df.to_csv(features_path)
        logger.info(f"Saved daily features to: {features_path}")
        
        # Save embeddings
        embeddings_path = os.path.join(output_dir, 'sentiment_embeddings.npz')
        embeddings_dict = {}
        
        for date, row in sentiment_df.iterrows():
            if isinstance(row['embedding'], np.ndarray):
                embeddings_dict[str(date)] = row['embedding']
            else:
                embeddings_dict[str(date)] = np.zeros(self.pca_dims if self.pca_dims > 0 else 768)
        
        np.savez(embeddings_path, **embeddings_dict)
        logger.info(f"Saved embeddings to: {embeddings_path}")
        
        # Save PCA model if used
        if self.embedding_reducer and self.embedding_reducer.fitted:
            pca_path = os.path.join(output_dir, 'pca_sentiment.joblib')
            self.embedding_reducer.save(pca_path)
            logger.info(f"Saved PCA model to: {pca_path}")
    
    def merge_with_master_dataset(self, 
                                 sentiment_df: pd.DataFrame,
                                 master_csv: str,
                                 output_dir: str = 'outputs/sentiment') -> pd.DataFrame:
        """
        Merge sentiment data with master dataset.
        
        Args:
            sentiment_df: Sentiment DataFrame
            master_csv: Path to master dataset CSV
            output_dir: Output directory
            
        Returns:
            Merged DataFrame
        """
        logger.info(f"Merging sentiment data with master dataset: {master_csv}")
        
        # Load master dataset
        master_df = pd.read_csv(master_csv)
        
        # Ensure Date column is datetime
        if 'Date' in master_df.columns:
            master_df['Date'] = pd.to_datetime(master_df['Date'])
            master_df = master_df.set_index('Date')
        
        # Merge datasets
        merged_df = self.aggregator.align_with_master_dataset(sentiment_df, master_df)
        
        # Save merged dataset
        merged_path = os.path.join(output_dir, f'final_with_sentiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv')
        merged_df.to_csv(merged_path)
        logger.info(f"Saved merged dataset to: {merged_path}")
        
        return merged_df
    
    def run_pipeline(self, 
                    texts_csv: Optional[str] = None,
                    master_csv: Optional[str] = None,
                    output_dir: str = 'outputs/sentiment') -> Dict[str, Any]:
        """
        Run the complete sentiment analysis pipeline.
        
        Args:
            texts_csv: Path to texts CSV file
            master_csv: Path to master dataset CSV
            output_dir: Output directory
            
        Returns:
            Dictionary with pipeline results
        """
        logger.info("🚀 Starting sentiment analysis pipeline...")
        
        try:
            # Load text data
            text_df = self.load_text_data(texts_csv)
            
            # Process texts
            processed_df = self.process_texts(text_df)
            
            if processed_df.empty:
                logger.warning("No texts processed successfully")
                return {'status': 'failed', 'reason': 'No texts processed'}
            
            # Aggregate sentiment
            sentiment_df = self.aggregate_sentiment(processed_df)
            
            # Reduce embeddings if requested
            if self.pca_dims > 0:
                sentiment_df = self.reduce_embeddings(sentiment_df)
            
            # Save results
            self.save_results(sentiment_df, output_dir)
            
            # Merge with master dataset if provided
            merged_df = None
            if master_csv and os.path.exists(master_csv):
                merged_df = self.merge_with_master_dataset(sentiment_df, master_csv, output_dir)
            
            # Generate summary
            summary = self._generate_summary(sentiment_df, merged_df)
            
            logger.info("✅ Sentiment analysis pipeline completed successfully!")
            
            return {
                'status': 'success',
                'sentiment_df': sentiment_df,
                'merged_df': merged_df,
                'summary': summary
            }
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return {'status': 'failed', 'reason': str(e)}
    
    def _generate_summary(self, sentiment_df: pd.DataFrame, merged_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Generate pipeline summary."""
        summary = {
            'date_range': {
                'start': str(sentiment_df.index.min()),
                'end': str(sentiment_df.index.max()),
                'total_days': len(sentiment_df)
            },
            'sentiment_stats': {
                'mean_polarity': float(sentiment_df['polarity_mean'].mean()),
                'std_polarity': float(sentiment_df['polarity_std'].mean()),
                'total_texts': int(sentiment_df['count_texts'].sum())
            },
            'missing_days': len(sentiment_df[sentiment_df['count_texts'] == 0]),
            'top_polarity_days': sentiment_df.nlargest(3, 'polarity_mean').index.tolist(),
            'bottom_polarity_days': sentiment_df.nsmallest(3, 'polarity_mean').index.tolist()
        }
        
        if merged_df is not None:
            summary['merged_dataset'] = {
                'total_rows': len(merged_df),
                'sentiment_features_added': len([col for col in merged_df.columns if 'polarity' in col or 'count_' in col])
            }
        
        return summary

def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(description='Sentiment Analysis Pipeline')
    
    parser.add_argument('--texts_csv', type=str, help='Path to texts CSV file')
    parser.add_argument('--model', type=str, choices=['finbert', 'bert', 'vader'], 
                       default='finbert', help='Sentiment model to use')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for inference')
    parser.add_argument('--pca_dims', type=int, default=0, help='PCA dimensions for embeddings (0 = no reduction)')
    parser.add_argument('--merge_with', type=str, help='Path to master dataset CSV to merge with')
    parser.add_argument('--outdir', type=str, default='outputs/sentiment', help='Output directory')
    parser.add_argument('--device', type=str, default='auto', help='Device to use (auto/cpu/cuda)')
    parser.add_argument('--min_length', type=int, default=15, help='Minimum text length')
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = SentimentPipeline(
        model_name=args.model,
        batch_size=args.batch_size,
        device=args.device,
        pca_dims=args.pca_dims,
        min_text_length=args.min_length
    )
    
    # Run pipeline
    results = pipeline.run_pipeline(
        texts_csv=args.texts_csv,
        master_csv=args.merge_with,
        output_dir=args.outdir
    )
    
    # Print results
    if results['status'] == 'success':
        summary = results['summary']
        print("\n" + "="*60)
        print("🎉 SENTIMENT ANALYSIS PIPELINE COMPLETED!")
        print("="*60)
        print(f"📅 Date Range: {summary['date_range']['start']} to {summary['date_range']['end']}")
        print(f"📊 Total Days: {summary['date_range']['total_days']}")
        print(f"📝 Total Texts: {summary['sentiment_stats']['total_texts']}")
        print(f"📈 Mean Polarity: {summary['sentiment_stats']['mean_polarity']:.4f}")
        print(f"📉 Missing Days: {summary['missing_days']}")
        print(f"🔝 Top Polarity Days: {summary['top_polarity_days']}")
        print(f"🔻 Bottom Polarity Days: {summary['bottom_polarity_days']}")
        
        if 'merged_dataset' in summary:
            print(f"🔗 Merged Dataset: {summary['merged_dataset']['total_rows']} rows")
            print(f"➕ Sentiment Features Added: {summary['merged_dataset']['sentiment_features_added']}")
        
        print(f"\n📁 Output Directory: {args.outdir}")
        print("="*60)
    else:
        print(f"❌ Pipeline failed: {results['reason']}")
        sys.exit(1)

if __name__ == "__main__":
    main()
