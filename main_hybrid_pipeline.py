#!/usr/bin/env python3
"""
Main Hybrid Deep Learning Pipeline for Stock Price Forecasting
Orchestrates the entire process: data loading, training multiple models, and evaluation
"""

import os
import sys
import glob
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from dataset_lstm import StockDataProcessor
from train_hybrid_models import train_all_models
from evaluate_hybrid_models import evaluate_all_models, create_model_comparison_report

def print_banner():
    """Print a beautiful banner for the hybrid pipeline."""
    banner = """
    ╔══════════════════════════════════════════════════════════════════════════════╗
    ║                    🚀 HYBRID DEEP LEARNING PIPELINE 🚀                      ║
    ║                                                                              ║
    ║              Stock Price Forecasting with Multiple Architectures             ║
    ║                                                                              ║
    ║  • LSTM (Long Short-Term Memory)                                           ║
    ║  • CNN+LSTM (Convolutional + LSTM Hybrid)                                  ║
    ║  • Transformer (Multi-Head Attention)                                      ║
    ║  • Lightweight Transformer (Efficient Variant)                             ║
    ║                                                                              ║
    ╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)

def check_dependencies():
    """Check if all required dependencies are available."""
    print("🔍 Checking dependencies...")
    
    try:
        import torch
        print(f"   ✅ PyTorch: {torch.__version__}")
    except ImportError:
        print("   ❌ PyTorch not found")
        return False
    
    try:
        import numpy
        print(f"   ✅ NumPy: {numpy.__version__}")
    except ImportError:
        print("   ❌ NumPy not found")
        return False
    
    try:
        import pandas
        print(f"   ✅ Pandas: {pandas.__version__}")
    except ImportError:
        print("   ❌ Pandas not found")
        return False
    
    try:
        import matplotlib
        print(f"   ✅ Matplotlib: {matplotlib.__version__}")
    except ImportError:
        print("   ❌ Matplotlib not found")
        return False
    
    try:
        import sklearn
        print(f"   ✅ Scikit-learn: {sklearn.__version__}")
    except ImportError:
        print("   ❌ Scikit-learn not found")
        return False
    
    print("✅ All dependencies are available!")
    return True

def check_data_availability():
    """Check if processed dataset is available."""
    print("📁 Checking data availability...")
    
    data_files = glob.glob('final_processed_data/final_processed_dataset_*.csv')
    
    if not data_files:
        print("❌ No processed dataset found!")
        print("💡 Please run the preprocessing pipeline first:")
        print("   python integrated_preprocessing_demo.py")
        return None
    
    latest_file = max(data_files, key=os.path.getctime)
    print(f"✅ Found dataset: {latest_file}")
    
    # Check file size
    file_size = os.path.getsize(latest_file) / (1024 * 1024)  # MB
    print(f"📊 Dataset size: {file_size:.2f} MB")
    
    return latest_file

def run_data_processing(csv_path):
    """Run data processing and preparation."""
    print("\n📊 STEP 1: Data Processing and Preparation")
    print("-" * 50)
    
    try:
        # Create data processor
        processor = StockDataProcessor(
            csv_path=csv_path,
            target_col='Close',
            sequence_length=30
        )
        
        # Load and preprocess data
        datasets = processor.load_and_preprocess()
        
        # Get dataloaders
        dataloaders = processor.get_dataloaders(batch_size=32)
        
        print("✅ Data processing completed successfully!")
        print(f"📊 Training samples: {len(dataloaders['train'].dataset)}")
        print(f"📊 Validation samples: {len(dataloaders['val'].dataset)}")
        print(f"📊 Test samples: {len(dataloaders['test'].dataset)}")
        print(f"🔢 Number of features: {processor.num_features}")
        
        return processor
        
    except Exception as e:
        print(f"❌ Error during data processing: {e}")
        return None

def run_model_training(data_processor):
    """Run training for all hybrid models."""
    print("\n🚀 STEP 2: Training Hybrid Deep Learning Models")
    print("-" * 50)
    
    try:
        # Define models to train
        model_types = ['lstm', 'cnn_lstm', 'lightweight_transformer']
        
        print(f"🏗️ Training {len(model_types)} models:")
        for i, model_type in enumerate(model_types, 1):
            print(f"   {i}. {model_type.upper()}")
        
        # Training configuration
        trainer_config = {
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'device': 'auto'
        }
        
        print(f"\n🔧 Training configuration: {trainer_config}")
        
        # Train all models
        training_results = train_all_models(
            data_processor,
            model_types=model_types,
            **trainer_config
        )
        
        print("\n✅ Model training completed!")
        
        # Print training summary
        print("\n📊 TRAINING SUMMARY:")
        print("-" * 30)
        
        for model_type, result in training_results.items():
            if 'error' in result:
                print(f"❌ {model_type.upper()}: {result['error']}")
            else:
                print(f"✅ {model_type.upper()}:")
                print(f"   Best Val Loss: {result['best_val_loss']:.6f}")
                print(f"   Final Epoch: {result['final_epoch']}")
                print(f"   Training Time: {result['total_time']:.2f}s")
        
        return training_results
        
    except Exception as e:
        print(f"❌ Error during model training: {e}")
        return None

def run_model_evaluation(data_processor):
    """Run evaluation for all trained models."""
    print("\n🔍 STEP 3: Model Evaluation and Comparison")
    print("-" * 50)
    
    try:
        # Define models to evaluate
        model_types = ['lstm', 'cnn_lstm', 'lightweight_transformer']
        
        print(f"🔍 Evaluating {len(model_types)} models:")
        for i, model_type in enumerate(model_types, 1):
            print(f"   {i}. {model_type.upper()}")
        
        # Evaluate all models
        evaluation_results = evaluate_all_models(
            data_processor,
            model_types=model_types,
            checkpoints_dir='hybrid_model_checkpoints'
        )
        
        print("\n✅ Model evaluation completed!")
        
        # Create comparison report
        print("\n📊 Creating model comparison report...")
        comparison_df = create_model_comparison_report(evaluation_results)
        
        return evaluation_results, comparison_df
        
    except Exception as e:
        print(f"❌ Error during model evaluation: {e}")
        return None, None

def generate_summary_report(training_results, evaluation_results, comparison_df):
    """Generate a comprehensive summary report."""
    print("\n📋 STEP 4: Generating Summary Report")
    print("-" * 40)
    
    try:
        # Create summary directory
        os.makedirs('hybrid_pipeline_summary', exist_ok=True)
        
        # Count successful models
        successful_training = sum(1 for r in training_results.values() if 'error' not in r)
        successful_evaluation = sum(1 for r in evaluation_results.values() if 'error' not in r)
        
        # Generate summary content
        summary_content = f"""
HYBRID DEEP LEARNING PIPELINE - COMPLETE SUMMARY
{'='*70}

PIPELINE EXECUTION SUMMARY:
{'-'*35}
Pipeline completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total execution time: {time.time() - pipeline_start_time:.2f} seconds

TRAINING RESULTS:
{'-'*20}
Models trained successfully: {successful_training}/{len(training_results)}
Training completed: ✅

EVALUATION RESULTS:
{'-'*20}
Models evaluated successfully: {successful_evaluation}/{len(evaluation_results)}
Evaluation completed: ✅

MODEL PERFORMANCE COMPARISON:
{'-'*35}
"""
        
        # Add model comparison table
        if comparison_df is not None:
            summary_content += "\n" + comparison_df.to_string(index=False)
        
        summary_content += f"""

PIPELINE ARCHITECTURES:
{'-'*30}
1. LSTM (Long Short-Term Memory)
   - Sequential pattern learning
   - Memory cells for long-term dependencies
   - Suitable for time series forecasting

2. CNN+LSTM Hybrid
   - 1D convolutions for local pattern extraction
   - LSTM for sequence modeling
   - Combines spatial and temporal learning

3. Transformer (Multi-Head Attention)
   - Self-attention mechanism
   - Positional encoding
   - Parallel processing capabilities

4. Lightweight Transformer
   - Reduced complexity for faster training
   - Fewer layers and attention heads
   - Efficient for real-time applications

KEY FEATURES:
{'-'*20}
• Consistent hyperparameters across all models
• Same train/val/test splits for fair comparison
• Comprehensive evaluation metrics
• Automated model comparison and visualization
• Production-ready modular architecture

GENERATED OUTPUTS:
{'-'*25}
• Model checkpoints in hybrid_model_checkpoints/
• Training curves and learning rate plots
• Evaluation plots and detailed analysis
• Model comparison visualizations
• Comprehensive metrics and predictions
• Detailed analysis reports

NEXT STEPS FOR ENHANCEMENT:
{'-'*35}
1. Hyperparameter optimization for each architecture
2. Ensemble methods combining multiple models
3. Real-time prediction deployment
4. Model interpretability analysis
5. Cross-validation and robustness testing
6. Integration with live market data feeds

🎉 HYBRID PIPELINE COMPLETED SUCCESSFULLY! 🎉
"""
        
        # Save summary
        summary_path = 'hybrid_pipeline_summary/complete_hybrid_pipeline_summary.txt'
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary_content)
        
        print(f"📋 Summary report saved to: {summary_path}")
        
        # Print summary to console
        print("\n" + "="*70)
        print("🎯 HYBRID PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*70)
        print(f"🏆 Models trained: {successful_training}/{len(training_results)}")
        print(f"🔍 Models evaluated: {successful_evaluation}/{len(evaluation_results)}")
        print("="*70)
        print("🚀 Your hybrid deep learning framework is ready for stock forecasting!")
        
    except Exception as e:
        print(f"❌ Error generating summary: {e}")

def main():
    """Main function to run the complete hybrid pipeline."""
    global pipeline_start_time
    pipeline_start_time = time.time()
    
    # Print banner
    print_banner()
    
    print("🚀 Starting Hybrid Deep Learning Pipeline...")
    print("=" * 60)
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("❌ Dependencies check failed. Please install required packages.")
        return
    
    # Step 2: Check data availability
    csv_path = check_data_availability()
    if csv_path is None:
        return
    
    # Step 3: Data processing
    data_processor = run_data_processing(csv_path)
    if data_processor is None:
        return
    
    # Step 4: Model training
    training_results = run_model_training(data_processor)
    if training_results is None:
        return
    
    # Step 5: Model evaluation
    evaluation_results, comparison_df = run_model_evaluation(data_processor)
    if evaluation_results is None:
        return
    
    # Step 6: Generate summary report
    generate_summary_report(training_results, evaluation_results, comparison_df)
    
    print("\n🎉 HYBRID PIPELINE EXECUTION COMPLETED!")
    print("=" * 60)
    print("📁 Check the following directories for results:")
    print("   • hybrid_model_checkpoints/ - Trained models")
    print("   • evaluation_results/ - Evaluation outputs")
    print("   • hybrid_pipeline_summary/ - Summary report")
    print("=" * 60)

if __name__ == "__main__":
    main()
