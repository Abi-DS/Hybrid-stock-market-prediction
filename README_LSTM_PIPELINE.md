# 🚀 LSTM Stock Price Forecasting Pipeline

A comprehensive **PyTorch-based LSTM pipeline** for stock price forecasting, specifically designed for the Indian market. This pipeline provides end-to-end deep learning capabilities from data processing to model evaluation.

## 🎯 **What This Pipeline Does**

- **📊 Data Processing**: Loads processed stock datasets and creates time series sequences
- **🏗️ Model Architecture**: Implements LSTM and Attention LSTM models with configurable parameters
- **🔥 Training**: Complete training loop with early stopping, validation, and checkpoint saving
- **🔍 Evaluation**: Comprehensive model evaluation with multiple metrics and visualizations
- **📈 Results**: Generates detailed reports, plots, and predictions for analysis

## 🏗️ **Architecture Overview**

```
Raw Stock Data → Preprocessing → Feature Engineering → LSTM Pipeline → Predictions
     ↓              ↓              ↓              ↓           ↓
  NSE/yFinance → Cleaning → Technical Indicators → Training → Evaluation
```

## 📁 **Project Structure**

```
stock_market/
├── 📊 dataset_lstm.py          # Custom PyTorch Dataset & DataLoader
├── 🏗️ model_lstm.py            # LSTM & Attention LSTM model definitions
├── 🔥 train_lstm.py            # Training loop with early stopping
├── 🔍 evaluate_lstm.py         # Model evaluation & visualization
├── 🚀 main_lstm_pipeline.py    # Complete pipeline orchestration
├── 📋 README_LSTM_PIPELINE.md  # This file
├── 📦 requirements.txt          # Python dependencies
└── 📁 final_processed_data/    # Your processed datasets
```

## 🚀 **Quick Start**

### **1. Install Dependencies**
```bash
pip install -r requirements.txt
```

### **2. Run Complete Pipeline**
```bash
python main_lstm_pipeline.py
```

### **3. Run Individual Components**
```bash
# Test data processing
python dataset_lstm.py

# Test model creation
python model_lstm.py

# Train model
python train_lstm.py

# Evaluate model
python evaluate_lstm.py
```

## 📊 **Data Requirements**

Your pipeline expects a processed dataset in the `final_processed_data/` directory with:
- **Target Column**: Any column ending with "Close" (e.g., `BSESN_Close`, `NSEI_Close`)
- **Features**: All remaining numeric columns (technical indicators, sentiment scores, etc.)
- **Format**: CSV with datetime index and numeric features

## 🏗️ **Model Architecture**

### **LSTM Model**
- **Input**: Sequence of features (default: 30 days)
- **LSTM Layers**: 2 layers with 64 hidden units
- **Dropout**: 0.2 for regularization
- **Output**: Next-day close price prediction

### **Attention LSTM Model**
- **Enhanced**: Multi-head attention mechanism
- **Better**: Sequence modeling and feature importance
- **Advanced**: Improved performance on complex patterns

## ⚙️ **Configuration Options**

### **Training Parameters**
```python
config = {
    'sequence_length': 30,      # Days of history to use
    'batch_size': 32,           # Training batch size
    'hidden_size': 64,          # LSTM hidden units
    'num_layers': 2,            # Number of LSTM layers
    'dropout': 0.2,             # Dropout rate
    'learning_rate': 0.001,     # Adam optimizer learning rate
    'weight_decay': 1e-5,       # L2 regularization
    'num_epochs': 100,          # Maximum training epochs
    'patience': 20              # Early stopping patience
}
```

### **Data Split Ratios**
- **Training**: 70% (chronological)
- **Validation**: 15% (chronological)
- **Test**: 15% (chronological)

## 📈 **Training Features**

### **Advanced Training**
- ✅ **Early Stopping**: Prevents overfitting
- ✅ **Learning Rate Scheduling**: Adaptive learning rates
- ✅ **Gradient Clipping**: Prevents exploding gradients
- ✅ **Checkpoint Saving**: Best model preservation
- ✅ **Progress Monitoring**: Real-time training updates

### **Training Outputs**
- `lstm_checkpoints/best_model.pth` - Best trained model
- `lstm_checkpoints/training_curves.png` - Loss curves
- `lstm_checkpoints/training_history.json` - Training metrics

## 🔍 **Evaluation Metrics**

### **Performance Metrics**
- **RMSE**: Root Mean Square Error
- **MAPE**: Mean Absolute Percentage Error
- **MAE**: Mean Absolute Error
- **R²**: Coefficient of determination
- **Directional Accuracy**: Trend prediction accuracy

### **Visualization Outputs**
- **Predicted vs Actual**: Line plots and scatter plots
- **Residuals Analysis**: Error distribution and patterns
- **Direction Analysis**: Trend prediction confusion matrix
- **Cumulative Returns**: Performance over time

## 💾 **Output Files**

### **Model Files**
```
lstm_checkpoints/
├── best_model.pth              # Trained model weights
├── training_curves.png         # Training visualization
└── training_history.json       # Training metrics
```

### **Evaluation Results**
```
evaluation_results/
├── evaluation_plots.png        # Main evaluation plots
├── additional_analysis.png     # Detailed analysis plots
├── results.json               # Evaluation metrics
├── predictions.csv            # Predictions vs actuals
└── detailed_analysis.txt      # Comprehensive analysis
```

### **Pipeline Summary**
```
pipeline_summary/
└── complete_pipeline_summary.txt  # Complete execution report
```

## 🎯 **Usage Examples**

### **Example 1: Complete Pipeline**
```bash
# Run everything from start to finish
python main_lstm_pipeline.py
```

### **Example 2: Custom Training**
```python
from dataset_lstm import StockDataProcessor
from model_lstm import create_model
from train_lstm import LSTMTrainer

# Load data
processor = StockDataProcessor(csv_path='your_data.csv')
datasets = processor.load_and_preprocess()
dataloaders = processor.get_dataloaders(batch_size=64)

# Create model
model = create_model(
    input_size=datasets['num_features'],
    hidden_size=128,
    num_layers=3
)

# Train
trainer = LSTMTrainer(model, dataloaders['train'], dataloaders['validation'])
results = trainer.train(num_epochs=200, patience=30)
```

### **Example 3: Model Evaluation**
```python
from evaluate_lstm import LSTMEvaluator

# Evaluate trained model
evaluator = LSTMEvaluator(model, dataloaders['test'], processor)
metrics, predictions, actuals = evaluator.evaluate()

# Generate plots and save results
evaluator.plot_results(predictions, actuals, 'my_results')
evaluator.save_results(metrics, predictions, actuals, 'my_results')
```

## 🔧 **Customization**

### **Model Architecture**
```python
# Custom LSTM configuration
model = create_model(
    input_size=150,
    model_type='lstm',          # or 'attention_lstm'
    hidden_size=128,
    num_layers=3,
    dropout=0.3,
    bidirectional=True
)
```

### **Training Configuration**
```python
# Custom training setup
trainer = LSTMTrainer(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    learning_rate=0.0005,
    weight_decay=1e-4
)
```

## 🚨 **Troubleshooting**

### **Common Issues**

#### **1. CUDA Out of Memory**
```bash
# Reduce batch size
python train_lstm.py --batch_size 16

# Or use CPU
export CUDA_VISIBLE_DEVICES=""
```

#### **2. Missing Dependencies**
```bash
# Install PyTorch
pip install torch torchvision

# Install other requirements
pip install -r requirements.txt
```

#### **3. Data Loading Errors**
```bash
# Check data format
python dataset_lstm.py

# Verify file paths
ls final_processed_data/
```

### **Performance Tips**
- **GPU**: Use CUDA for faster training
- **Batch Size**: Adjust based on available memory
- **Sequence Length**: Longer sequences = more memory usage
- **Model Size**: Larger models need more training time

## 📊 **Performance Benchmarks**

### **Expected Results**
- **Training Time**: 10-30 minutes (depending on data size)
- **Validation Loss**: Should decrease over time
- **Test RMSE**: Varies by market conditions
- **Directional Accuracy**: 55-70% (market dependent)

### **Model Comparison**
| Model Type | Parameters | Training Time | Accuracy |
|------------|------------|---------------|----------|
| LSTM | ~50K | Fast | Good |
| Attention LSTM | ~60K | Medium | Better |
| Bidirectional LSTM | ~100K | Slow | Best |

## 🔮 **Future Enhancements**

### **Planned Features**
- **Ensemble Methods**: Combine multiple models
- **Real-time Prediction**: Live market forecasting
- **Hyperparameter Tuning**: Automated optimization
- **Model Interpretability**: Feature importance analysis
- **Deployment Tools**: Production-ready serving

### **Advanced Models**
- **Transformer**: Attention-based architecture
- **Temporal Fusion**: Multi-horizon forecasting
- **Graph Neural Networks**: Market relationship modeling

## 📚 **References**

- **PyTorch Documentation**: https://pytorch.org/docs/
- **LSTM Paper**: Hochreiter & Schmidhuber (1997)
- **Attention Mechanism**: Vaswani et al. (2017)
- **Time Series Forecasting**: Best practices and methodologies

## 🤝 **Contributing**

1. **Fork** the repository
2. **Create** a feature branch
3. **Implement** your improvements
4. **Test** thoroughly
5. **Submit** a pull request

## 📄 **License**

This project is licensed under the MIT License - see the LICENSE file for details.

## 🎉 **Get Started!**

Your LSTM pipeline is ready! Start with:

```bash
python main_lstm_pipeline.py
```

**Happy Forecasting! 🚀📈**

---

*Built with ❤️ for the Indian Stock Market*

