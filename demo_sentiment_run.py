#!/usr/bin/env python3
"""
Demo Script for Sentiment Analysis Pipeline
Demonstrates the sentiment extraction and integration process
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add nlp directory to path
sys.path.append('nlp')

from sentiment_pipeline import SentimentPipeline
from sentiment_utils import create_sample_text_data

def create_demo_master_dataset():
    """Create a sample master dataset for demonstration."""
    print("📊 Creating demo master dataset...")
    
    # Create date range
    start_date = datetime.now() - timedelta(days=30)
    dates = [start_date + timedelta(days=i) for i in range(30)]
    
    # Create sample price data
    np.random.seed(42)
    base_price = 100.0
    prices = [base_price]
    
    for i in range(1, 30):
        # Random walk with slight upward bias
        change = np.random.normal(0.001, 0.02)
        new_price = prices[-1] * (1 + change)
        prices.append(new_price)
    
    # Create DataFrame
    master_data = []
    for i, date in enumerate(dates):
        master_data.append({
            'Date': date.date(),
            'Open': prices[i] * (1 + np.random.normal(0, 0.005)),
            'High': prices[i] * (1 + abs(np.random.normal(0, 0.01))),
            'Low': prices[i] * (1 - abs(np.random.normal(0, 0.01))),
            'Close': prices[i],
            'Volume': np.random.randint(1000000, 5000000),
            'RSI': np.random.uniform(30, 70),
            'MACD': np.random.normal(0, 0.5),
            'BB_Upper': prices[i] * 1.02,
            'BB_Lower': prices[i] * 0.98
        })
    
    master_df = pd.DataFrame(master_data)
    master_df['Date'] = pd.to_datetime(master_df['Date'])
    master_df = master_df.set_index('Date')
    
    # Save master dataset
    os.makedirs('demo_data', exist_ok=True)
    master_path = 'demo_data/demo_master_dataset.csv'
    master_df.to_csv(master_path)
    
    print(f"✅ Created demo master dataset: {master_path}")
    print(f"   📅 Date range: {master_df.index.min().date()} to {master_df.index.max().date()}")
    print(f"   📊 Rows: {len(master_df)}")
    print(f"   🔢 Features: {len(master_df.columns)}")
    
    return master_path

def create_demo_text_data():
    """Create sample text data for demonstration."""
    print("📝 Creating demo text data...")
    
    # Create sample financial texts with realistic patterns
    positive_texts = [
        "Great earnings report! Stock price soaring to new heights",
        "Strong quarterly results beat expectations significantly",
        "Market rally continues with bullish sentiment",
        "Company announces major expansion plans",
        "Revenue growth exceeds analyst predictions",
        "Positive outlook for next quarter",
        "Strong fundamentals driving stock higher",
        "Investor confidence at all-time high",
        "Breakthrough product launch successful",
        "Partnership deal boosts market position"
    ]
    
    negative_texts = [
        "Market crash fears as volatility spikes",
        "Poor earnings results disappoint investors",
        "Regulatory concerns weigh on stock prices",
        "Economic downturn impacts market performance",
        "Company faces major lawsuit and legal issues",
        "Competition intensifies market pressure",
        "Supply chain disruptions affect operations",
        "Management changes create uncertainty",
        "Credit rating downgrade concerns",
        "Market correction expected soon"
    ]
    
    neutral_texts = [
        "Market remains stable with minimal changes",
        "Regular trading session with normal volume",
        "Company releases standard quarterly update",
        "No significant market movements today",
        "Standard business operations continue as usual",
        "Analyst maintains neutral rating",
        "Market consolidation phase continues",
        "Regular dividend payment announced",
        "Standard regulatory filing submitted",
        "Normal trading patterns observed"
    ]
    
    all_texts = positive_texts + negative_texts + neutral_texts
    
    # Generate sample data with realistic date distribution
    import random
    random.seed(42)
    
    data = []
    base_date = datetime.now() - timedelta(days=30)
    
    # Create more texts for recent dates (simulating real-world patterns)
    for day in range(30):
        current_date = base_date + timedelta(days=day)
        
        # More texts for recent days
        texts_per_day = max(1, int(10 - day * 0.2))
        
        for _ in range(texts_per_day):
            data.append({
                'datetime': current_date + timedelta(
                    hours=random.randint(9, 16),
                    minutes=random.randint(0, 59)
                ),
                'text': random.choice(all_texts),
                'source': random.choice(['twitter', 'news', 'reddit', 'bloomberg']),
                'likes': random.randint(0, 1000),
                'retweets': random.randint(0, 100),
                'comments': random.randint(0, 50)
            })
    
    text_df = pd.DataFrame(data)
    
    # Save text data
    text_path = 'demo_data/demo_text_data.csv'
    text_df.to_csv(text_path, index=False)
    
    print(f"✅ Created demo text data: {text_path}")
    print(f"   📝 Total texts: {len(text_df)}")
    print(f"   📅 Date range: {text_df['datetime'].min()} to {text_df['datetime'].max()}")
    print(f"   📊 Sources: {text_df['source'].value_counts().to_dict()}")
    
    return text_path

def run_sentiment_demo():
    """Run the complete sentiment analysis demonstration."""
    print("🚀 SENTIMENT ANALYSIS DEMONSTRATION")
    print("="*60)
    
    # Create demo data
    master_path = create_demo_master_dataset()
    text_path = create_demo_text_data()
    
    print("\n" + "="*60)
    print("🔍 RUNNING SENTIMENT ANALYSIS PIPELINE")
    print("="*60)
    
    # Test different model configurations
    configs = [
        {'model': 'vader', 'pca_dims': 0, 'name': 'VADER (Fast)'},
        {'model': 'finbert', 'pca_dims': 64, 'name': 'FinBERT + PCA'},
        {'model': 'bert', 'pca_dims': 32, 'name': 'BERT + PCA'}
    ]
    
    results = {}
    
    for config in configs:
        print(f"\n{'='*40}")
        print(f"🧪 Testing: {config['name']}")
        print(f"{'='*40}")
        
        try:
            # Create pipeline
            pipeline = SentimentPipeline(
                model_name=config['model'],
                batch_size=8,  # Smaller batch for demo
                device='auto',
                pca_dims=config['pca_dims'],
                min_text_length=10
            )
            
            # Run pipeline
            output_dir = f"demo_outputs/{config['model']}"
            result = pipeline.run_pipeline(
                texts_csv=text_path,
                master_csv=master_path,
                output_dir=output_dir
            )
            
            if result['status'] == 'success':
                results[config['name']] = result
                summary = result['summary']
                
                print(f"✅ {config['name']} completed successfully!")
                print(f"   📊 Processed {summary['sentiment_stats']['total_texts']} texts")
                print(f"   📅 Covered {summary['date_range']['total_days']} days")
                print(f"   📈 Mean polarity: {summary['sentiment_stats']['mean_polarity']:.4f}")
                print(f"   📁 Output: {output_dir}")
            else:
                print(f"❌ {config['name']} failed: {result['reason']}")
                
        except Exception as e:
            print(f"❌ {config['name']} error: {e}")
    
    # Generate comparison report
    if results:
        print("\n" + "="*60)
        print("📊 SENTIMENT ANALYSIS COMPARISON")
        print("="*60)
        
        comparison_data = []
        for name, result in results.items():
            summary = result['summary']
            comparison_data.append({
                'Model': name,
                'Texts Processed': summary['sentiment_stats']['total_texts'],
                'Days Covered': summary['date_range']['total_days'],
                'Mean Polarity': f"{summary['sentiment_stats']['mean_polarity']:.4f}",
                'Missing Days': summary['missing_days'],
                'Status': 'Success'
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        # Save comparison
        comparison_path = 'demo_outputs/sentiment_comparison.csv'
        os.makedirs('demo_outputs', exist_ok=True)
        comparison_df.to_csv(comparison_path, index=False)
        print(f"\n📋 Comparison saved to: {comparison_path}")
    
    print("\n" + "="*60)
    print("🎉 DEMONSTRATION COMPLETED!")
    print("="*60)
    print("📁 Check the following directories for results:")
    print("   • demo_data/ - Sample datasets")
    print("   • demo_outputs/ - Sentiment analysis results")
    print("   • demo_outputs/*/sentiment_daily_features.csv - Daily sentiment features")
    print("   • demo_outputs/*/sentiment_embeddings.npz - Text embeddings")
    print("   • demo_outputs/*/final_with_sentiment_*.csv - Merged datasets")
    print("="*60)

def analyze_results():
    """Analyze the generated sentiment results."""
    print("\n🔍 ANALYZING SENTIMENT RESULTS")
    print("="*40)
    
    # Find result files
    result_dirs = [d for d in os.listdir('demo_outputs') if os.path.isdir(f'demo_outputs/{d}')]
    
    for result_dir in result_dirs:
        print(f"\n📊 Results from {result_dir}:")
        
        # Load daily features
        features_path = f'demo_outputs/{result_dir}/sentiment_daily_features.csv'
        if os.path.exists(features_path):
            df = pd.read_csv(features_path, index_col=0)
            df.index = pd.to_datetime(df.index)
            
            print(f"   📅 Date range: {df.index.min().date()} to {df.index.max().date()}")
            print(f"   📝 Total texts: {df['count_texts'].sum()}")
            print(f"   📈 Mean polarity: {df['polarity_mean'].mean():.4f}")
            print(f"   📊 Polarity std: {df['polarity_std'].mean():.4f}")
            print(f"   📉 Days with no texts: {len(df[df['count_texts'] == 0])}")
            
                    # Show top and bottom polarity days
        if len(df) > 0 and 'polarity_mean' in df.columns:
            try:
                # Convert polarity_mean to numeric if it's not already
                df['polarity_mean'] = pd.to_numeric(df['polarity_mean'], errors='coerce')
                
                # Filter out NaN values
                df_clean = df.dropna(subset=['polarity_mean'])
                
                if len(df_clean) > 0:
                    top_days = df_clean.nlargest(3, 'polarity_mean')
                    bottom_days = df_clean.nsmallest(3, 'polarity_mean')
                    
                    print(f"   🔝 Top polarity days:")
                    for date, row in top_days.iterrows():
                        print(f"      {date.date()}: {row['polarity_mean']:.4f} ({row['count_texts']} texts)")
                    
                    print(f"   🔻 Bottom polarity days:")
                    for date, row in bottom_days.iterrows():
                        print(f"      {date.date()}: {row['polarity_mean']:.4f} ({row['count_texts']} texts)")
                else:
                    print("   📊 No valid polarity data to analyze")
            except Exception as e:
                print(f"   ⚠️ Error analyzing polarity data: {e}")
        else:
            print("   📊 No polarity data available")
        
        # Check merged dataset
        merged_files = [f for f in os.listdir(f'demo_outputs/{result_dir}') if f.startswith('final_with_sentiment_')]
        if merged_files:
            merged_path = f'demo_outputs/{result_dir}/{merged_files[0]}'
            merged_df = pd.read_csv(merged_path, index_col=0)
            merged_df.index = pd.to_datetime(merged_df.index)
            
            sentiment_cols = [col for col in merged_df.columns if 'polarity' in col or 'count_' in col]
            print(f"   🔗 Merged dataset: {len(merged_df)} rows, {len(sentiment_cols)} sentiment features")

if __name__ == "__main__":
    # Run the demonstration
    run_sentiment_demo()
    
    # Analyze results
    analyze_results()
    
    print("\n🎯 NEXT STEPS:")
    print("1. Check the generated files in demo_outputs/")
    print("2. Examine sentiment_daily_features.csv for daily sentiment scores")
    print("3. Load sentiment_embeddings.npz for text embeddings")
    print("4. Use final_with_sentiment_*.csv in your forecasting models")
    print("5. Integrate sentiment features with your existing LSTM/CNN/Transformer models")
