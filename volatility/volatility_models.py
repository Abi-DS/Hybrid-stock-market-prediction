"""
Advanced Volatility Modeling Module
Implements GARCH, EGARCH, and GJR-GARCH models for stock market volatility forecasting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import warnings
import logging
from datetime import datetime
import json
import os

# Try to import arch package, fallback to basic implementation if not available
try:
    from arch import arch_model
    from arch.univariate import GARCH, EGARCH, GJR
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    warnings.warn("ARCH package not available. Install with: pip install arch")

logger = logging.getLogger(__name__)

class VolatilityModeler:
    """Advanced volatility modeling with GARCH, EGARCH, and GJR-GARCH models"""
    
    def __init__(self, output_dir: str = "volatility/outputs"):
        self.output_dir = output_dir
        self.arch_available = ARCH_AVAILABLE
        self.models = {}
        self.results = {}
        
        # Create output directories
        os.makedirs(f"{output_dir}/models", exist_ok=True)
        os.makedirs(f"{output_dir}/forecasts", exist_ok=True)
        os.makedirs(f"{output_dir}/plots", exist_ok=True)
        os.makedirs(f"{output_dir}/reports", exist_ok=True)
        
        logger.info(f"VolatilityModeler initialized. ARCH available: {self.arch_available}")
    
    def prepare_data(self, data: pd.DataFrame, price_col: str = 'Close', 
                    return_col: str = None) -> pd.DataFrame:
        """Prepare data for volatility modeling"""
        try:
            df = data.copy()
            
            # Calculate returns if not provided
            if return_col is None or return_col not in df.columns:
                df['Returns'] = df[price_col].pct_change().dropna()
                return_col = 'Returns'
            else:
                df = df.dropna(subset=[return_col])
            
            # Remove infinite values
            df = df.replace([np.inf, -np.inf], np.nan).dropna()
            
            # Calculate additional volatility features
            df['Returns_Squared'] = df[return_col] ** 2
            df['Abs_Returns'] = np.abs(df[return_col])
            df['Log_Returns'] = np.log(df[price_col] / df[price_col].shift(1))
            
            logger.info(f"Data prepared: {len(df)} observations, {len(df.columns)} features")
            return df
            
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            return None
    
    def fit_garch_models(self, returns: pd.Series, model_types: List[str] = None) -> Dict[str, Any]:
        """Fit multiple GARCH models to returns data"""
        if not self.arch_available:
            logger.warning("ARCH package not available. Using basic volatility estimation.")
            return self._basic_volatility_estimation(returns)
        
        if model_types is None:
            model_types = ['GARCH', 'EGARCH', 'GJR-GARCH']
        
        results = {}
        
        try:
            # Ensure returns are clean
            returns_clean = returns.dropna()
            
            for model_type in model_types:
                logger.info(f"Fitting {model_type} model...")
                
                try:
                    if model_type == 'GARCH':
                        model = arch_model(returns_clean, vol='GARCH', p=1, q=1)
                    elif model_type == 'EGARCH':
                        model = arch_model(returns_clean, vol='EGARCH', p=1, q=1)
                    elif model_type == 'GJR-GARCH':
                        model = arch_model(returns_clean, vol='GARCH', p=1, o=1, q=1)
                    else:
                        logger.warning(f"Unknown model type: {model_type}")
                        continue
                    
                    # Fit the model
                    fitted_model = model.fit(disp='off')
                    
                    # Store results
                    results[model_type] = {
                        'model': fitted_model,
                        'aic': fitted_model.aic,
                        'bic': fitted_model.bic,
                        'loglikelihood': fitted_model.loglikelihood,
                        'params': fitted_model.params.to_dict(),
                        'conditional_volatility': fitted_model.conditional_volatility,
                        'residuals': fitted_model.resid,
                        'standardized_residuals': fitted_model.std_resid
                    }
                    
                    logger.info(f"{model_type} fitted successfully. AIC: {fitted_model.aic:.4f}")
                    
                except Exception as e:
                    logger.error(f"Error fitting {model_type}: {e}")
                    results[model_type] = {'error': str(e)}
            
            self.results = results
            return results
            
        except Exception as e:
            logger.error(f"Error in fit_garch_models: {e}")
            return {'error': str(e)}
    
    def _basic_volatility_estimation(self, returns: pd.Series) -> Dict[str, Any]:
        """Basic volatility estimation when ARCH package is not available"""
        try:
            returns_clean = returns.dropna()
            
            # Simple GARCH-like estimation
            returns_squared = returns_clean ** 2
            
            # EWMA volatility (GARCH-like)
            alpha = 0.1
            beta = 0.85
            omega = returns_squared.mean() * (1 - alpha - beta)
            
            volatility = np.zeros_like(returns_clean)
            volatility[0] = returns_squared.std()
            
            for i in range(1, len(volatility)):
                volatility[i] = np.sqrt(omega + alpha * returns_squared.iloc[i-1] + beta * volatility[i-1]**2)
            
            results = {
                'Basic_GARCH': {
                    'conditional_volatility': pd.Series(volatility, index=returns_clean.index),
                    'params': {'omega': omega, 'alpha': alpha, 'beta': beta},
                    'aic': np.nan,
                    'bic': np.nan,
                    'loglikelihood': np.nan
                }
            }
            
            logger.info("Basic volatility estimation completed")
            return results
            
        except Exception as e:
            logger.error(f"Error in basic volatility estimation: {e}")
            return {'error': str(e)}
    
    def forecast_volatility(self, model_name: str, steps: int = 10) -> Dict[str, Any]:
        """Generate volatility forecasts"""
        try:
            if model_name not in self.results or 'error' in self.results[model_name]:
                logger.error(f"Model {model_name} not found or has errors")
                return {'error': f"Model {model_name} not available"}
            
            model = self.results[model_name]['model']
            
            if not self.arch_available:
                # Basic forecast using EWMA
                last_vol = self.results[model_name]['conditional_volatility'].iloc[-1]
                forecast = [last_vol] * steps
                return {
                    'forecast': forecast,
                    'forecast_index': range(steps),
                    'model_name': model_name
                }
            
            # Generate forecasts
            forecasts = model.forecast(horizon=steps)
            
            forecast_variance = forecasts.variance.iloc[-1].values
            forecast_volatility = np.sqrt(forecast_variance)
            
            result = {
                'forecast': forecast_volatility.tolist(),
                'forecast_variance': forecast_variance.tolist(),
                'forecast_index': range(1, steps + 1),
                'model_name': model_name,
                'forecast_date': datetime.now().isoformat()
            }
            
            # Save forecast
            forecast_file = f"{self.output_dir}/forecasts/{model_name}_forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(forecast_file, 'w') as f:
                json.dump(result, f, indent=2, default=str)
            
            logger.info(f"Volatility forecast generated for {model_name}: {steps} steps")
            return result
            
        except Exception as e:
            logger.error(f"Error forecasting volatility: {e}")
            return {'error': str(e)}
    
    def compare_models(self) -> Dict[str, Any]:
        """Compare different volatility models"""
        try:
            if not self.results:
                logger.warning("No models to compare")
                return {'error': 'No models available for comparison'}
            
            comparison = {
                'model_comparison': {},
                'best_model': None,
                'ranking': []
            }
            
            valid_models = {k: v for k, v in self.results.items() if 'error' not in v}
            
            if not valid_models:
                return {'error': 'No valid models for comparison'}
            
            # Compare by AIC
            aic_scores = {}
            for model_name, result in valid_models.items():
                if 'aic' in result and not np.isnan(result['aic']):
                    aic_scores[model_name] = result['aic']
            
            if aic_scores:
                best_model = min(aic_scores, key=aic_scores.get)
                comparison['best_model'] = best_model
                
                # Create ranking
                ranking = sorted(aic_scores.items(), key=lambda x: x[1])
                comparison['ranking'] = [{'model': name, 'aic': score} for name, score in ranking]
                
                # Model comparison details
                for model_name, result in valid_models.items():
                    comparison['model_comparison'][model_name] = {
                        'aic': result.get('aic', np.nan),
                        'bic': result.get('bic', np.nan),
                        'loglikelihood': result.get('loglikelihood', np.nan),
                        'params': result.get('params', {})
                    }
            
            # Save comparison
            comparison_file = f"{self.output_dir}/reports/model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(comparison_file, 'w') as f:
                json.dump(comparison, f, indent=2, default=str)
            
            logger.info(f"Model comparison completed. Best model: {comparison.get('best_model', 'None')}")
            return comparison
            
        except Exception as e:
            logger.error(f"Error comparing models: {e}")
            return {'error': str(e)}
    
    def plot_volatility_analysis(self, returns: pd.Series, save_plots: bool = True) -> List[str]:
        """Create comprehensive volatility analysis plots"""
        try:
            plot_files = []
            
            # 1. Returns and Volatility Time Series
            fig, axes = plt.subplots(2, 1, figsize=(15, 10))
            
            # Returns plot
            axes[0].plot(returns.index, returns.values, alpha=0.7, linewidth=0.8)
            axes[0].set_title('Returns Time Series', fontsize=14, fontweight='bold')
            axes[0].set_ylabel('Returns')
            axes[0].grid(True, alpha=0.3)
            
            # Volatility plot (if models are fitted)
            if self.results:
                for model_name, result in self.results.items():
                    if 'conditional_volatility' in result and 'error' not in result:
                        axes[1].plot(result['conditional_volatility'].index, 
                                   result['conditional_volatility'].values, 
                                   label=f'{model_name} Volatility', alpha=0.8)
                
                axes[1].set_title('Conditional Volatility', fontsize=14, fontweight='bold')
                axes[1].set_ylabel('Volatility')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            else:
                # Basic volatility
                rolling_vol = returns.rolling(20).std()
                axes[1].plot(rolling_vol.index, rolling_vol.values, label='Rolling Volatility (20)')
                axes[1].set_title('Rolling Volatility', fontsize=14, fontweight='bold')
                axes[1].set_ylabel('Volatility')
                axes[1].legend()
                axes[1].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_plots:
                plot_file = f"{self.output_dir}/plots/volatility_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                plot_files.append(plot_file)
            
            plt.close()
            
            # 2. Model Comparison Plot (if multiple models)
            if len(self.results) > 1:
                fig, ax = plt.subplots(figsize=(12, 8))
                
                valid_models = {k: v for k, v in self.results.items() if 'error' not in v}
                
                for model_name, result in valid_models.items():
                    if 'conditional_volatility' in result:
                        ax.plot(result['conditional_volatility'].index, 
                               result['conditional_volatility'].values, 
                               label=f'{model_name}', alpha=0.8, linewidth=2)
                
                ax.set_title('Volatility Model Comparison', fontsize=14, fontweight='bold')
                ax.set_ylabel('Conditional Volatility')
                ax.legend()
                ax.grid(True, alpha=0.3)
                
                if save_plots:
                    plot_file = f"{self.output_dir}/plots/model_comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                    plot_files.append(plot_file)
                
                plt.close()
            
            # 3. Residuals Analysis (if models are fitted)
            if self.results:
                valid_models = {k: v for k, v in self.results.items() if 'error' not in v}
                
                if valid_models:
                    n_models = len(valid_models)
                    fig, axes = plt.subplots(n_models, 2, figsize=(15, 5*n_models))
                    
                    if n_models == 1:
                        axes = axes.reshape(1, -1)
                    
                    for i, (model_name, result) in enumerate(valid_models.items()):
                        if 'standardized_residuals' in result:
                            residuals = result['standardized_residuals']
                            
                            # Residuals time series
                            axes[i, 0].plot(residuals.index, residuals.values, alpha=0.7)
                            axes[i, 0].set_title(f'{model_name} - Standardized Residuals')
                            axes[i, 0].set_ylabel('Residuals')
                            axes[i, 0].grid(True, alpha=0.3)
                            
                            # Residuals histogram
                            axes[i, 1].hist(residuals.values, bins=50, alpha=0.7, density=True)
                            axes[i, 1].set_title(f'{model_name} - Residuals Distribution')
                            axes[i, 1].set_xlabel('Residuals')
                            axes[i, 1].set_ylabel('Density')
                            axes[i, 1].grid(True, alpha=0.3)
                    
                    plt.tight_layout()
                    
                    if save_plots:
                        plot_file = f"{self.output_dir}/plots/residuals_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                        plot_files.append(plot_file)
                    
                    plt.close()
            
            logger.info(f"Volatility analysis plots created: {len(plot_files)} files")
            return plot_files
            
        except Exception as e:
            logger.error(f"Error creating volatility plots: {e}")
            return []
    
    def generate_volatility_report(self, returns: pd.Series) -> Dict[str, Any]:
        """Generate comprehensive volatility analysis report"""
        try:
            report = {
                'timestamp': datetime.now().isoformat(),
                'data_info': {
                    'n_observations': len(returns),
                    'date_range': f"{returns.index.min()} to {returns.index.max()}",
                    'mean_return': returns.mean(),
                    'std_return': returns.std(),
                    'skewness': returns.skew(),
                    'kurtosis': returns.kurtosis()
                },
                'models_fitted': list(self.results.keys()),
                'model_results': {},
                'forecasts': {},
                'plots_generated': []
            }
            
            # Add model results
            for model_name, result in self.results.items():
                if 'error' not in result:
                    report['model_results'][model_name] = {
                        'aic': result.get('aic', np.nan),
                        'bic': result.get('bic', np.nan),
                        'loglikelihood': result.get('loglikelihood', np.nan),
                        'params': result.get('params', {}),
                        'volatility_mean': result.get('conditional_volatility', pd.Series()).mean(),
                        'volatility_std': result.get('conditional_volatility', pd.Series()).std()
                    }
                else:
                    report['model_results'][model_name] = {'error': result['error']}
            
            # Generate forecasts for each model
            for model_name in self.results.keys():
                if 'error' not in self.results[model_name]:
                    forecast = self.forecast_volatility(model_name, steps=10)
                    if 'error' not in forecast:
                        report['forecasts'][model_name] = forecast
            
            # Generate plots
            plot_files = self.plot_volatility_analysis(returns)
            report['plots_generated'] = plot_files
            
            # Model comparison
            comparison = self.compare_models()
            if 'error' not in comparison:
                report['model_comparison'] = comparison
            
            # Save report
            report_file = f"{self.output_dir}/reports/volatility_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(report_file, 'w') as f:
                json.dump(report, f, indent=2, default=str)
            
            logger.info(f"Volatility report generated: {report_file}")
            return report
            
        except Exception as e:
            logger.error(f"Error generating volatility report: {e}")
            return {'error': str(e)}

def main():
    """Test volatility modeling module"""
    print("🧪 Testing Volatility Modeling Module...")
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    returns = np.random.normal(0, 0.02, 1000)
    returns = pd.Series(returns, index=dates)
    
    # Test volatility modeler
    modeler = VolatilityModeler()
    
    # Prepare data
    data = pd.DataFrame({'Returns': returns})
    prepared_data = modeler.prepare_data(data, return_col='Returns')
    
    if prepared_data is not None:
        # Fit models
        results = modeler.fit_garch_models(prepared_data['Returns'])
        print(f"✅ Models fitted: {len(results)} models")
        
        # Generate report
        report = modeler.generate_volatility_report(prepared_data['Returns'])
        print(f"✅ Report generated: {len(report.get('plots_generated', []))} plots")
        
        print("🎉 Volatility modeling test completed!")

if __name__ == "__main__":
    main()




