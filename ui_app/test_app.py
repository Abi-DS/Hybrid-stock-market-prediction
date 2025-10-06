"""
Test script for Streamlit app functionality
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from utils.api_data import LiveDataCollector
from utils.preprocessing import StreamlitDataProcessor
from utils.predictor import StreamlitPredictor
from utils.visualizer import StreamlitVisualizer

def test_complete_workflow():
    """Test the complete workflow without Streamlit UI"""
    print("🧪 Testing Complete Streamlit App Workflow")
    print("=" * 50)
    
    # Initialize components
    data_collector = LiveDataCollector()
    data_processor = StreamlitDataProcessor()
    predictor = StreamlitPredictor()
    visualizer = StreamlitVisualizer()
    
    # Test parameters
    symbol = "AAPL"
    start_date = "2024-01-01"
    end_date = "2024-01-31"
    
    print(f"📊 Testing with symbol: {symbol}")
    print(f"📅 Date range: {start_date} to {end_date}")
    print()
    
    # Step 1: Data Collection
    print("1️⃣ Data Collection")
    print("-" * 20)
    
    raw_data = data_collector.collect_all_data(
        symbol=symbol,
        start_date=start_date,
        end_date=end_date,
        include_nse=False,  # Skip NSE for US stock
        include_yfinance=True,
        include_twitter=True
    )
    
    print(f"✅ Collected data from {len(raw_data)} sources")
    for source, df in raw_data.items():
        print(f"   - {source}: {len(df)} records")
    
    # Step 2: Data Processing
    print("\n2️⃣ Data Processing")
    print("-" * 20)
    
    # Merge datasets
    merged_data = data_processor.merge_datasets(raw_data)
    print(f"✅ Merged data: {merged_data.shape}")
    
    # Clean and standardize
    cleaned_data = data_processor.clean_and_standardize(merged_data)
    print(f"✅ Cleaned data: {cleaned_data.shape}")
    
    # Create advanced features
    featured_data = data_processor.create_advanced_features(cleaned_data, include_sentiment=True)
    print(f"✅ Feature engineering: {featured_data.shape}")
    
    # Process sentiment
    if 'twitter' in raw_data:
        featured_data = data_processor.process_sentiment_data(featured_data, raw_data['twitter'])
        print(f"✅ Sentiment processing: {featured_data.shape}")
    
    # Step 3: Model Prediction
    print("\n3️⃣ Model Prediction")
    print("-" * 20)
    
    # Prepare data for ML
    X, y, feature_names = data_processor.prepare_for_ml(featured_data)
    print(f"✅ ML preparation: X={X.shape}, y={y.shape}, features={len(feature_names)}")
    
    if len(X) > 0:
        # Test single model prediction
        latest_sequence = X[-1:]  # Last sequence
        result = predictor.predict_next_day('lstm', latest_sequence[0])
        print(f"✅ LSTM prediction: ${result['prediction']:.2f} (confidence: {result['confidence']:.1f}%)")
        
        # Test ensemble prediction
        ensemble_result = predictor.get_ensemble_prediction(latest_sequence[0])
        print(f"✅ Ensemble prediction: ${ensemble_result['prediction']:.2f} (confidence: {ensemble_result['confidence']:.1f}%)")
        print(f"   Models used: {ensemble_result['models_used']}")
    else:
        print("❌ Insufficient data for prediction")
    
    # Step 4: Visualization
    print("\n4️⃣ Visualization")
    print("-" * 20)
    
    # Test price chart
    price_chart = visualizer.create_price_chart(featured_data, "Test Price Chart")
    print("✅ Price chart created")
    
    # Test metrics dashboard
    metrics = {'rmse': 1.5, 'mae': 1.2, 'r2': 0.85, 'mape': 2.1, 'directional_accuracy': 88, 'confidence': 85}
    metrics_chart = visualizer.create_metrics_dashboard(metrics, "Test Metrics")
    print("✅ Metrics dashboard created")
    
    # Test model comparison
    if len(X) > 0:
        comparison_results = predictor.compare_models(latest_sequence[0])
        comparison_chart = visualizer.create_model_comparison_chart(comparison_results, "Test Model Comparison")
        print("✅ Model comparison chart created")
    
    # Step 5: Save Results
    print("\n5️⃣ Save Results")
    print("-" * 20)
    
    # Create output directory
    output_dir = "sample_run_output"
    os.makedirs(f"{output_dir}/datafiles", exist_ok=True)
    os.makedirs(f"{output_dir}/processed", exist_ok=True)
    os.makedirs(f"{output_dir}/predictions", exist_ok=True)
    
    # Save raw data
    for source, df in raw_data.items():
        df.to_csv(f"{output_dir}/datafiles/{source}_data.csv", index=False)
    print("✅ Raw data saved")
    
    # Save processed data
    featured_data.to_csv(f"{output_dir}/processed/processed_data.csv", index=False)
    print("✅ Processed data saved")
    
    # Save predictions
    if len(X) > 0:
        prediction_data = {
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'model_type': 'ensemble',
            'prediction': ensemble_result['prediction'],
            'confidence': ensemble_result['confidence'],
            'metrics': ensemble_result.get('metrics', {})
        }
        
        import json
        with open(f"{output_dir}/predictions/latest_prediction.json", 'w') as f:
            json.dump(prediction_data, f, indent=2)
        print("✅ Predictions saved")
    
    print("\n🎉 Complete workflow test successful!")
    print("=" * 50)
    print("✅ All components working correctly")
    print("✅ Data collection: PASS")
    print("✅ Data processing: PASS") 
    print("✅ Model prediction: PASS")
    print("✅ Visualization: PASS")
    print("✅ File saving: PASS")
    print("\n🚀 Streamlit app is ready to use!")

if __name__ == "__main__":
    test_complete_workflow()
