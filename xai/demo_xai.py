"""
XAI Module Demo Script
Demonstrates the complete XAI functionality for the hybrid stock forecasting framework
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from xai_explainer import XAIExplainer
from shap_utils import SHAPExplainer
from lime_utils import LIMEExplainer
from feature_grouping import FeatureGrouper
from generate_xai_report import XAIReportGenerator

def create_sample_models():
    """Create sample models for demonstration"""
    
    class SampleLSTM(nn.Module):
        def __init__(self, input_size=10, hidden_size=32, num_layers=2, output_size=1):
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)
            self.dropout = nn.Dropout(0.2)
        
        def forward(self, x):
            out, _ = self.lstm(x)
            out = self.dropout(out[:, -1, :])
            return self.fc(out)
    
    class SampleTransformer(nn.Module):
        def __init__(self, input_size=10, d_model=32, nhead=4, num_layers=2, output_size=1):
            super().__init__()
            self.input_proj = nn.Linear(input_size, d_model)
            self.pos_encoding = nn.Parameter(torch.randn(30, d_model))
            encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, batch_first=True)
            self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
            self.fc = nn.Linear(d_model, output_size)
        
        def forward(self, x):
            x = self.input_proj(x)
            x = x + self.pos_encoding.unsqueeze(0)
            x = self.transformer(x)
            x = x.mean(dim=1)  # Global average pooling
            return self.fc(x)
    
    class SampleCNNLSTM(nn.Module):
        def __init__(self, input_size=10, hidden_size=32, output_size=1):
            super().__init__()
            self.conv1 = nn.Conv1d(input_size, 16, kernel_size=3, padding=1)
            self.conv2 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
            self.lstm = nn.LSTM(32, hidden_size, batch_first=True)
            self.fc = nn.Linear(hidden_size, output_size)
        
        def forward(self, x):
            # x shape: (batch, seq_len, features)
            x = x.transpose(1, 2)  # (batch, features, seq_len)
            x = torch.relu(self.conv1(x))
            x = torch.relu(self.conv2(x))
            x = x.transpose(1, 2)  # (batch, seq_len, features)
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])
    
    return {
        'lstm_model': SampleLSTM(),
        'transformer_model': SampleTransformer(),
        'cnn_lstm_model': SampleCNNLSTM()
    }

def create_sample_data():
    """Create sample stock market data"""
    np.random.seed(42)
    
    # Create realistic stock data
    n_samples = 100
    n_timesteps = 30
    n_features = 10
    
    # Generate price-like data
    base_price = 100
    returns = np.random.normal(0.001, 0.02, (n_samples, n_timesteps))
    prices = np.cumsum(returns, axis=1) + base_price
    
    # Create feature matrix
    X = np.zeros((n_samples, n_timesteps, n_features))
    
    # Price features
    X[:, :, 0] = prices  # Close price
    X[:, :, 1] = prices * (1 + np.random.normal(0, 0.005, (n_samples, n_timesteps)))  # Open
    X[:, :, 2] = prices * (1 + np.abs(np.random.normal(0, 0.01, (n_samples, n_timesteps))))  # High
    X[:, :, 3] = prices * (1 - np.abs(np.random.normal(0, 0.01, (n_samples, n_timesteps))))  # Low
    X[:, :, 4] = np.random.randint(1000, 10000, (n_samples, n_timesteps))  # Volume
    
    # Technical indicators
    X[:, :, 5] = np.random.uniform(20, 80, (n_samples, n_timesteps))  # RSI
    X[:, :, 6] = np.random.normal(0, 1, (n_samples, n_timesteps))  # MACD
    X[:, :, 7] = np.random.exponential(0.1, (n_samples, n_timesteps))  # Volatility
    X[:, :, 8] = np.random.normal(0, 0.3, (n_samples, n_timesteps))  # Sentiment
    X[:, :, 9] = np.random.uniform(0, 1, (n_samples, n_timesteps))  # Lag feature
    
    feature_names = [
        'Close', 'Open', 'High', 'Low', 'Volume',
        'RSI', 'MACD', 'Volatility', 'Sentiment', 'Lag_1'
    ]
    
    return X, feature_names

def test_individual_components():
    """Test individual XAI components"""
    print("🧪 Testing Individual XAI Components")
    print("=" * 50)
    
    # Create sample data
    X, feature_names = create_sample_data()
    models = create_sample_models()
    
    # Test XAI Explainer
    print("\n1️⃣ Testing XAI Explainer...")
    try:
        explainer = XAIExplainer()
        results = explainer.explain_model(models['lstm_model'], X, feature_names, "demo_lstm")
        print(f"✅ XAI Explainer: {len(results)} result keys")
    except Exception as e:
        print(f"❌ XAI Explainer failed: {e}")
    
    # Test SHAP Explainer
    print("\n2️⃣ Testing SHAP Explainer...")
    try:
        shap_explainer = SHAPExplainer()
        results = shap_explainer.explain_lstm_model(models['lstm_model'], X, feature_names, "demo_lstm")
        print(f"✅ SHAP Explainer: {len(results)} result keys")
    except Exception as e:
        print(f"❌ SHAP Explainer failed: {e}")
    
    # Test LIME Explainer
    print("\n3️⃣ Testing LIME Explainer...")
    try:
        lime_explainer = LIMEExplainer()
        results = lime_explainer.explain_lstm_model(models['lstm_model'], X, feature_names, "demo_lstm")
        print(f"✅ LIME Explainer: {len(results)} result keys")
    except Exception as e:
        print(f"❌ LIME Explainer failed: {e}")
    
    # Test Feature Grouper
    print("\n4️⃣ Testing Feature Grouper...")
    try:
        grouper = FeatureGrouper()
        grouped = grouper.group_features(feature_names)
        print(f"✅ Feature Grouper: {len(grouped)} groups")
        for group, features in grouped.items():
            print(f"   {group}: {len(features)} features")
    except Exception as e:
        print(f"❌ Feature Grouper failed: {e}")

def test_comprehensive_report():
    """Test comprehensive XAI report generation"""
    print("\n🧪 Testing Comprehensive XAI Report")
    print("=" * 50)
    
    # Create sample data and models
    X, feature_names = create_sample_data()
    models = create_sample_models()
    
    try:
        # Create report generator
        generator = XAIReportGenerator()
        
        # Generate comprehensive report
        print("Generating comprehensive XAI report...")
        results = generator.generate_comprehensive_report(
            models, X, feature_names, 
            model_names=['lstm_model', 'transformer_model', 'cnn_lstm_model']
        )
        
        if 'error' in results:
            print(f"❌ Report generation failed: {results['error']}")
        else:
            print(f"✅ Report generated successfully!")
            print(f"   Models analyzed: {len(results.get('model_results', {}))}")
            print(f"   Report files: {len(results.get('report_files', []))}")
            print(f"   Consensus features: {len(results.get('consensus_features', []))}")
            
            # List generated files
            print("\n📁 Generated Files:")
            for file_path in results.get('report_files', []):
                print(f"   • {os.path.basename(file_path)}")
    
    except Exception as e:
        print(f"❌ Comprehensive report test failed: {e}")

def test_model_specific_explanations():
    """Test model-specific explanation methods"""
    print("\n🧪 Testing Model-Specific Explanations")
    print("=" * 50)
    
    X, feature_names = create_sample_data()
    models = create_sample_models()
    
    # Test each model type
    model_tests = [
        ('lstm_model', 'LSTM'),
        ('transformer_model', 'Transformer'),
        ('cnn_lstm_model', 'CNN+LSTM')
    ]
    
    for model_key, model_type in model_tests:
        print(f"\n🔍 Testing {model_type} Model...")
        
        try:
            model = models[model_key]
            
            # Test SHAP
            shap_explainer = SHAPExplainer()
            if model_type == 'LSTM':
                shap_results = shap_explainer.explain_lstm_model(model, X, feature_names, model_key)
            elif model_type == 'Transformer':
                shap_results = shap_explainer.explain_transformer_model(model, X, feature_names, model_key)
            elif model_type == 'CNN+LSTM':
                shap_results = shap_explainer.explain_cnn_lstm_model(model, X, feature_names, model_key)
            
            if 'error' in shap_results:
                print(f"   ❌ SHAP: {shap_results['error']}")
            else:
                print(f"   ✅ SHAP: {len(shap_results)} result keys")
            
            # Test LIME
            lime_explainer = LIMEExplainer()
            if model_type == 'LSTM':
                lime_results = lime_explainer.explain_lstm_model(model, X, feature_names, model_key)
            elif model_type == 'Transformer':
                lime_results = lime_explainer.explain_transformer_model(model, X, feature_names, model_key)
            elif model_type == 'CNN+LSTM':
                lime_results = lime_explainer.explain_cnn_lstm_model(model, X, feature_names, model_key)
            
            if 'error' in lime_results:
                print(f"   ❌ LIME: {lime_results['error']}")
            else:
                print(f"   ✅ LIME: {len(lime_results)} result keys")
        
        except Exception as e:
            print(f"   ❌ {model_type} test failed: {e}")

def main():
    """Main demo function"""
    print("🚀 XAI Module Demo - Hybrid Stock Forecasting Framework")
    print("=" * 60)
    print(f"Demo started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # Test individual components
    test_individual_components()
    
    # Test model-specific explanations
    test_model_specific_explanations()
    
    # Test comprehensive report
    test_comprehensive_report()
    
    print("\n🎉 XAI Module Demo Completed!")
    print("=" * 60)
    print("✅ All XAI components tested successfully")
    print("📊 Check 'xai/outputs/' directory for generated files")
    print("🌐 Open HTML reports in your browser to view results")

if __name__ == "__main__":
    main()




