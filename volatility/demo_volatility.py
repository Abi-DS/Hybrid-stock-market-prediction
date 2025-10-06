"""
Volatility Modeling Demo Script
Demonstrates GARCH, EGARCH, and GJR-GARCH models for stock market volatility
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from volatility_models import VolatilityModeler
from volatility_utils import VolatilityFeatureEngineer, VolatilityAnalyzer

def create_realistic_stock_data(n_days: int = 1000) -> pd.DataFrame:
    """Create realistic stock market data with volatility clustering"""
    np.random.seed(42)
    
    # Generate dates
    start_date = datetime.now() - timedelta(days=n_days)
    dates = pd.date_range(start_date, periods=n_days, freq='D')
    
    # Generate price data with volatility clustering
    prices = [100]  # Starting price
    returns = []
    volatility = 0.02  # Initial volatility
    
    for i in range(1, n_days):
        # GARCH-like volatility process
        omega = 0.0001
        alpha = 0.1
        beta = 0.85
        
        # Update volatility
        if i > 1:
            volatility = np.sqrt(omega + alpha * returns[-1]**2 + beta * volatility**2)
        
        # Generate return
        return_val = np.random.normal(0, volatility)
        returns.append(return_val)
        
        # Update price
        new_price = prices[-1] * (1 + return_val)
        prices.append(new_price)
    
    # Create DataFrame
    data = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'Returns': [0] + returns  # First return is 0
    })
    
    return data

def test_volatility_models():
    """Test GARCH, EGARCH, and GJR-GARCH models"""
    print("🧪 Testing Volatility Models")
    print("=" * 50)
    
    # Create sample data
    print("Creating realistic stock data...")
    data = create_realistic_stock_data(1000)
    print(f"✅ Data created: {len(data)} days, {data['Date'].min()} to {data['Date'].max()}")
    
    # Initialize volatility modeler
    modeler = VolatilityModeler("volatility/outputs")
    
    # Prepare data
    print("\nPreparing data for volatility modeling...")
    prepared_data = modeler.prepare_data(data, price_col='Close', return_col='Returns')
    print(f"✅ Data prepared: {len(prepared_data)} observations")
    
    # Fit GARCH models
    print("\nFitting GARCH models...")
    model_results = modeler.fit_garch_models(prepared_data['Returns'])
    
    if 'error' in model_results:
        print(f"❌ Model fitting failed: {model_results['error']}")
        return
    
    print(f"✅ Models fitted: {len(model_results)} models")
    for model_name, result in model_results.items():
        if 'error' not in result:
            print(f"   • {model_name}: AIC = {result.get('aic', 'N/A'):.4f}")
        else:
            print(f"   • {model_name}: Error - {result['error']}")
    
    # Generate forecasts
    print("\nGenerating volatility forecasts...")
    for model_name in model_results.keys():
        if 'error' not in model_results[model_name]:
            forecast = modeler.forecast_volatility(model_name, steps=10)
            if 'error' not in forecast:
                print(f"✅ {model_name} forecast: {len(forecast['forecast'])} steps")
            else:
                print(f"❌ {model_name} forecast failed: {forecast['error']}")
    
    # Compare models
    print("\nComparing models...")
    comparison = modeler.compare_models()
    if 'error' not in comparison:
        print(f"✅ Model comparison completed")
        if 'best_model' in comparison:
            print(f"   Best model: {comparison['best_model']}")
        if 'ranking' in comparison:
            print("   Model ranking:")
            for i, model_info in enumerate(comparison['ranking'][:3]):
                print(f"     {i+1}. {model_info['model']}: AIC = {model_info['aic']:.4f}")
    else:
        print(f"❌ Model comparison failed: {comparison['error']}")
    
    # Generate comprehensive report
    print("\nGenerating volatility report...")
    report = modeler.generate_volatility_report(prepared_data['Returns'])
    if 'error' not in report:
        print(f"✅ Report generated")
        print(f"   Models analyzed: {len(report.get('model_results', {}))}")
        print(f"   Plots generated: {len(report.get('plots_generated', []))}")
        print(f"   Forecasts: {len(report.get('forecasts', {}))}")
    else:
        print(f"❌ Report generation failed: {report['error']}")
    
    return modeler, prepared_data

def test_volatility_features():
    """Test volatility feature engineering"""
    print("\n🧪 Testing Volatility Feature Engineering")
    print("=" * 50)
    
    # Create sample data
    data = create_realistic_stock_data(500)
    
    # Test feature engineer
    engineer = VolatilityFeatureEngineer()
    
    print("Calculating volatility features...")
    data_with_features = engineer.calculate_volatility_features(data)
    
    volatility_features = [col for col in data_with_features.columns if 'Vol' in col]
    print(f"✅ Volatility features calculated: {len(volatility_features)} features")
    print(f"   Features: {', '.join(volatility_features[:10])}{'...' if len(volatility_features) > 10 else ''}")
    
    # Test volatility ratios
    print("\nCalculating volatility ratios...")
    data_with_ratios = engineer.calculate_volatility_ratios(data_with_features)
    ratio_features = [col for col in data_with_ratios.columns if 'Ratio' in col or 'Efficiency' in col]
    print(f"✅ Volatility ratios calculated: {len(ratio_features)} features")
    
    # Test regime detection
    print("\nDetecting volatility regimes...")
    data_with_regimes = engineer.detect_volatility_regimes(data_with_ratios, method='kmeans')
    regime_cols = [col for col in data_with_regimes.columns if 'Regime' in col]
    print(f"✅ Volatility regimes detected: {len(regime_cols)} regime columns")
    
    # Test forecasts
    print("\nCalculating volatility forecasts...")
    data_with_forecasts = engineer.calculate_volatility_forecasts(data_with_regimes)
    forecast_cols = [col for col in data_with_forecasts.columns if 'Forecast' in col]
    print(f"✅ Volatility forecasts calculated: {len(forecast_cols)} forecast features")
    
    return data_with_forecasts

def test_volatility_analysis():
    """Test volatility analysis and risk metrics"""
    print("\n🧪 Testing Volatility Analysis")
    print("=" * 50)
    
    # Create sample data
    data = create_realistic_stock_data(1000)
    
    # Test analyzer
    analyzer = VolatilityAnalyzer()
    
    print("Analyzing volatility clustering...")
    clustering_analysis = analyzer.analyze_volatility_clustering(data['Returns'])
    if 'error' not in clustering_analysis:
        print(f"✅ Volatility clustering analysis completed")
        print(f"   Clustering present: {clustering_analysis.get('volatility_clustering_present', 'Unknown')}")
        print(f"   ARCH effects present: {clustering_analysis.get('arch_effects_present', 'Unknown')}")
    else:
        print(f"❌ Clustering analysis failed: {clustering_analysis['error']}")
    
    print("\nCalculating risk metrics...")
    risk_metrics = analyzer.calculate_volatility_risk_metrics(data['Returns'])
    if 'error' not in risk_metrics:
        print(f"✅ Risk metrics calculated: {len(risk_metrics)} metrics")
        print(f"   VaR 95%: {risk_metrics.get('var_95', 'N/A'):.4f}")
        print(f"   VaR 99%: {risk_metrics.get('var_99', 'N/A'):.4f}")
        print(f"   Max Drawdown: {risk_metrics.get('max_drawdown', 'N/A'):.4f}")
        print(f"   Sharpe Ratio: {risk_metrics.get('sharpe_ratio', 'N/A'):.4f}")
    else:
        print(f"❌ Risk metrics calculation failed: {risk_metrics['error']}")
    
    print("\nCreating volatility plots...")
    plot_files = analyzer.plot_volatility_analysis(data, save_path="volatility/outputs/plots")
    print(f"✅ Volatility plots created: {len(plot_files)} files")
    
    return risk_metrics

def main():
    """Main demo function"""
    print("🚀 Volatility Modeling Demo - GARCH/EGARCH/GJR-GARCH")
    print("=" * 60)
    print(f"Demo started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    try:
        # Test volatility models
        modeler, prepared_data = test_volatility_models()
        
        # Test feature engineering
        data_with_features = test_volatility_features()
        
        # Test analysis
        risk_metrics = test_volatility_analysis()
        
        print("\n🎉 Volatility Modeling Demo Completed Successfully!")
        print("=" * 60)
        print("✅ GARCH/EGARCH/GJR-GARCH models tested")
        print("✅ Volatility feature engineering tested")
        print("✅ Volatility analysis and risk metrics tested")
        print("📊 Check 'volatility/outputs/' directory for generated files")
        print("📈 Volatility models are ready for integration!")
        
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()




