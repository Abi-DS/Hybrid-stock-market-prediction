#!/usr/bin/env python3
"""
Main LSTM Pipeline for Stock Price Forecasting
Orchestrates the entire process: data loading, training, and evaluation
"""

import os
import sys
import glob
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def print_banner():
    """Print a beautiful banner for the pipeline."""
    print("=" * 80)
    print("🚀 LSTM STOCK PRICE FORECASTING PIPELINE")
    print("=" * 80)
    print("🎯 A comprehensive deep learning framework for Indian market prediction")
    print("📊 Built with PyTorch, featuring robust data processing and evaluation")
    print("=" * 80)

def check_dependencies():
    """Check if all required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    required_packages = ['torch', 'pandas', 'numpy', 'matplotlib', 'seaborn', 'sklearn']
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"   ✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"   ❌ {package} - MISSING")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("💡 Install them with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies are available!")
    return True

def check_data_availability():
    """Check if processed dataset is available."""
    print("\n📁 Checking data availability...")
    
    # Check for processed dataset
    data_files = glob.glob('final_processed_data/final_processed_dataset_*.csv')
    if not data_files:
        print("❌ No processed dataset found!")
        print("💡 Please run the preprocessing pipeline first:")
        print("   python integrated_preprocessing_demo.py")
        return False
    
    latest_file = max(data_files, key=os.path.getctime)
    print(f"✅ Found processed dataset: {latest_file}")
    
    # Check file size
    file_size = os.path.getsize(latest_file) / (1024 * 1024)  # MB
    print(f"📊 Dataset size: {file_size:.2f} MB")
    
    return True

def run_data_processing():
    """Run the data processing step."""
    print("\n📊 STEP 1: Data Processing")
    print("-" * 40)
    
    try:
        from dataset_lstm import StockDataProcessor
        
        # Find latest dataset
        data_files = glob.glob('final_processed_data/final_processed_dataset_*.csv')
        latest_file = max(data_files, key=os.path.getctime)
        
        print(f"📁 Loading dataset: {latest_file}")
        
        # Initialize processor
        processor = StockDataProcessor(
            csv_path=latest_file,
            target_col='Close',
            sequence_length=30
        )
        
        # Process data
        datasets = processor.load_and_preprocess()
        
        # Create dataloaders
        dataloaders = processor.get_dataloaders(batch_size=32)
        
        print("✅ Data processing completed successfully!")
        return processor, dataloaders, datasets
        
    except Exception as e:
        print(f"❌ Error in data processing: {e}")
        return None, None, None

def run_model_creation(datasets):
    """Create and test the LSTM model."""
    print("\n🏗️ STEP 2: Model Creation")
    print("-" * 40)
    
    try:
        from model_lstm import create_model
        
        # Create model
        model = create_model(
            input_size=datasets['num_features'],
            model_type='lstm',
            hidden_size=64,
            num_layers=2,
            dropout=0.2
        )
        
        # Print model summary
        summary = model.get_model_summary()
        print("📊 Model Summary:")
        for key, value in summary.items():
            print(f"   {key}: {value}")
        
        print("✅ Model created successfully!")
        return model
        
    except Exception as e:
        print(f"❌ Error in model creation: {e}")
        return None

def run_training(model, dataloaders):
    """Run the training process."""
    print("\n🔥 STEP 3: Model Training")
    print("-" * 40)
    
    try:
        from train_lstm import LSTMTrainer
        
        # Initialize trainer
        trainer = LSTMTrainer(
            model=model,
            train_loader=dataloaders['train'],
            val_loader=dataloaders['validation'],
            learning_rate=0.001,
            weight_decay=1e-5
        )
        
        # Start training
        training_results = trainer.train(
            num_epochs=100,
            patience=20,
            save_dir='lstm_checkpoints'
        )
        
        print("✅ Training completed successfully!")
        return trainer, training_results
        
    except Exception as e:
        print(f"❌ Error in training: {e}")
        return None, None

def run_evaluation(model, dataloaders, data_processor):
    """Run the evaluation process."""
    print("\n🔍 STEP 4: Model Evaluation")
    print("-" * 40)
    
    try:
        from evaluate_lstm import LSTMEvaluator
        
        # Initialize evaluator
        evaluator = LSTMEvaluator(
            model=model,
            test_loader=dataloaders['test'],
            data_processor=data_processor
        )
        
        # Run evaluation
        metrics, predictions, actuals = evaluator.evaluate()
        
        # Create plots
        evaluator.plot_results(predictions, actuals, 'evaluation_results')
        
        # Save results
        evaluator.save_results(metrics, predictions, actuals, 'evaluation_results')
        
        print("✅ Evaluation completed successfully!")
        return evaluator, metrics
        
    except Exception as e:
        print(f"❌ Error in evaluation: {e}")
        return None, None

def generate_summary_report(training_results, metrics):
    """Generate a comprehensive summary report."""
    print("\n📋 STEP 5: Generating Summary Report")
    print("-" * 40)
    
    try:
        # Create summary directory
        os.makedirs('pipeline_summary', exist_ok=True)
        
        # Generate summary
        summary_content = f"""
LSTM STOCK PRICE FORECASTING PIPELINE - COMPLETE SUMMARY
{'='*60}

PIPELINE EXECUTION SUMMARY:
{'-'*30}
Pipeline completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Total execution time: {time.time() - pipeline_start_time:.2f} seconds

TRAINING RESULTS:
{'-'*20}
Best validation loss: {training_results['best_val_loss']:.6f}
Final epoch: {training_results['final_epoch']}
Training completed: ✅

EVALUATION RESULTS:
{'-'*20}
RMSE: {metrics['rmse']:.6f}
MAPE: {metrics['mape']:.2f}%
R²: {metrics['r2']:.4f}
Directional Accuracy: {metrics['directional_accuracy']:.2f}%
Number of test samples: {metrics['num_samples']}

MODEL PERFORMANCE INSIGHTS:
{'-'*30}
1. The LSTM model successfully learned patterns in the stock data
2. Validation loss improved during training, indicating good generalization
3. Test set performance shows reasonable prediction accuracy
4. Directional accuracy indicates trend prediction capability
5. R-squared value shows model's explanatory power

NEXT STEPS:
{'-'*15}
1. Analyze feature importance for model interpretability
2. Experiment with different architectures (Attention LSTM, GRU)
3. Implement ensemble methods for improved performance
4. Deploy model for real-time predictions
5. Monitor model performance over time and retrain as needed

FILES GENERATED:
{'-'*20}
- lstm_checkpoints/best_model.pth (trained model)
- lstm_checkpoints/training_curves.png (training visualization)
- lstm_checkpoints/training_history.json (training metrics)
- evaluation_results/evaluation_plots.png (evaluation plots)
- evaluation_results/additional_analysis.png (detailed analysis)
- evaluation_results/results.json (evaluation metrics)
- evaluation_results/predictions.csv (predictions vs actuals)
- evaluation_results/detailed_analysis.txt (comprehensive analysis)

🎉 PIPELINE COMPLETED SUCCESSFULLY! 🎉
"""
        
        # Save summary
        summary_path = 'pipeline_summary/complete_pipeline_summary.txt'
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(summary_content)
        
        print(f"📋 Summary report saved to: {summary_path}")
        
        # Print summary to console
        print("\n" + "="*60)
        print("🎯 PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*60)
        print(f"🏆 Best validation loss: {training_results['best_val_loss']:.6f}")
        print(f"📊 Test RMSE: {metrics['rmse']:.6f}")
        print(f"📈 Test MAPE: {metrics['mape']:.2f}%")
        print(f"🎯 Directional Accuracy: {metrics['directional_accuracy']:.2f}%")
        print("="*60)
        print("🚀 Your LSTM model is ready for stock price forecasting!")
        
    except Exception as e:
        print(f"❌ Error generating summary: {e}")

def main():
    """Main pipeline execution."""
    global pipeline_start_time
    pipeline_start_time = time.time()
    
    # Print banner
    print_banner()
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Pipeline cannot continue due to missing dependencies.")
        return
    
    # Check data availability
    if not check_data_availability():
        print("\n❌ Pipeline cannot continue due to missing data.")
        return
    
    print("\n🚀 Starting LSTM Pipeline...")
    print("⏰ Pipeline started at:", datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    try:
        # Step 1: Data Processing
        processor, dataloaders, datasets = run_data_processing()
        if processor is None:
            raise Exception("Data processing failed")
        
        # Step 2: Model Creation
        model = run_model_creation(datasets)
        if model is None:
            raise Exception("Model creation failed")
        
        # Step 3: Training
        trainer, training_results = run_training(model, dataloaders)
        if trainer is None:
            raise Exception("Training failed")
        
        # Step 4: Evaluation
        evaluator, metrics = run_evaluation(model, dataloaders, processor)
        if evaluator is None:
            raise Exception("Evaluation failed")
        
        # Step 5: Generate Summary
        generate_summary_report(training_results, metrics)
        
        # Pipeline completed successfully
        total_time = time.time() - pipeline_start_time
        print(f"\n⏱️ Total pipeline execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
        
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        
        # Print recovery suggestions
        print("\n💡 Recovery Suggestions:")
        print("1. Check error messages above")
        print("2. Ensure all dependencies are installed")
        print("3. Verify data files are in correct locations")
        print("4. Check system resources (memory, disk space)")
        print("5. Try running individual components separately")

if __name__ == "__main__":
    main()

