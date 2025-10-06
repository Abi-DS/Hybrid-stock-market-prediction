"""
Volatility Utilities Module
Helper functions for volatility analysis and feature engineering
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

logger = logging.getLogger(__name__)

class VolatilityFeatureEngineer:
    """Advanced volatility feature engineering"""
    
    def __init__(self):
        self.features = {}
        logger.info("VolatilityFeatureEngineer initialized")
    
    def calculate_volatility_features(self, data: pd.DataFrame, 
                                    price_col: str = 'Close',
                                    return_col: str = None) -> pd.DataFrame:
        """Calculate comprehensive volatility features"""
        try:
            df = data.copy()
            
            # Calculate returns if not provided
            if return_col is None or return_col not in df.columns:
                df['Returns'] = df[price_col].pct_change()
                return_col = 'Returns'
            
            # Basic volatility measures
            df['Volatility_5'] = df[return_col].rolling(5).std()
            df['Volatility_10'] = df[return_col].rolling(10).std()
            df['Volatility_20'] = df[return_col].rolling(20).std()
            df['Volatility_30'] = df[return_col].rolling(30).std()
            
            # Volatility of volatility
            df['Vol_Of_Vol_10'] = df['Volatility_10'].rolling(10).std()
            df['Vol_Of_Vol_20'] = df['Volatility_20'].rolling(20).std()
            
            # GARCH-like features
            df['Returns_Squared'] = df[return_col] ** 2
            df['Abs_Returns'] = np.abs(df[return_col])
            df['Log_Returns'] = np.log(df[price_col] / df[price_col].shift(1))
            
            # Volatility clustering indicators
            df['Vol_Clustering_5'] = df['Volatility_5'].rolling(5).mean()
            df['Vol_Clustering_10'] = df['Volatility_10'].rolling(10).mean()
            
            # High volatility periods
            vol_threshold = df['Volatility_20'].quantile(0.8)
            df['High_Vol_Period'] = (df['Volatility_20'] > vol_threshold).astype(int)
            
            # Volatility persistence
            df['Vol_Persistence_5'] = df['Volatility_5'].shift(1)
            df['Vol_Persistence_10'] = df['Volatility_10'].shift(1)
            
            # Volatility momentum
            df['Vol_Momentum_5'] = df['Volatility_5'] - df['Volatility_5'].shift(5)
            df['Vol_Momentum_10'] = df['Volatility_10'] - df['Volatility_10'].shift(10)
            
            # Volatility regime indicators
            df['Vol_Regime'] = pd.cut(df['Volatility_20'], 
                                    bins=3, 
                                    labels=['Low', 'Medium', 'High'])
            
            # Volatility percentiles
            df['Vol_Percentile_20'] = df['Volatility_20'].rolling(100).rank(pct=True)
            df['Vol_Percentile_50'] = df['Volatility_20'].rolling(200).rank(pct=True)
            
            logger.info(f"Volatility features calculated: {len([col for col in df.columns if 'Vol' in col])} features")
            return df
            
        except Exception as e:
            logger.error(f"Error calculating volatility features: {e}")
            return data
    
    def calculate_volatility_ratios(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate volatility ratios and relationships"""
        try:
            df = data.copy()
            
            # Volatility ratios
            df['Vol_Ratio_5_20'] = df['Volatility_5'] / df['Volatility_20']
            df['Vol_Ratio_10_20'] = df['Volatility_10'] / df['Volatility_20']
            df['Vol_Ratio_20_30'] = df['Volatility_20'] / df['Volatility_30']
            
            # Volatility efficiency
            df['Vol_Efficiency_5'] = df['Returns'].rolling(5).std() / df['Abs_Returns'].rolling(5).mean()
            df['Vol_Efficiency_10'] = df['Returns'].rolling(10).std() / df['Abs_Returns'].rolling(10).mean()
            
            # Volatility skewness and kurtosis
            df['Vol_Skewness_10'] = df['Returns'].rolling(10).skew()
            df['Vol_Kurtosis_10'] = df['Returns'].rolling(10).kurt()
            
            # Volatility autocorrelation
            df['Vol_Autocorr_5'] = df['Volatility_5'].rolling(20).apply(lambda x: x.autocorr(lag=1))
            df['Vol_Autocorr_10'] = df['Volatility_10'].rolling(20).apply(lambda x: x.autocorr(lag=1))
            
            logger.info("Volatility ratios calculated")
            return df
            
        except Exception as e:
            logger.error(f"Error calculating volatility ratios: {e}")
            return data
    
    def detect_volatility_regimes(self, data: pd.DataFrame, 
                                vol_col: str = 'Volatility_20',
                                method: str = 'kmeans') -> pd.DataFrame:
        """Detect volatility regimes using different methods"""
        try:
            df = data.copy()
            
            if method == 'kmeans':
                from sklearn.cluster import KMeans
                
                # Prepare data for clustering
                vol_data = df[vol_col].dropna().values.reshape(-1, 1)
                
                # K-means clustering
                kmeans = KMeans(n_clusters=3, random_state=42)
                regimes = kmeans.fit_predict(vol_data)
                
                # Map regimes to labels
                regime_labels = ['Low_Vol', 'Medium_Vol', 'High_Vol']
                df['Vol_Regime_KMeans'] = pd.Series(regimes, index=df[vol_col].dropna().index).map(
                    lambda x: regime_labels[x] if not np.isnan(x) else np.nan
                )
                
            elif method == 'quantile':
                # Quantile-based regimes
                q33 = df[vol_col].quantile(0.33)
                q67 = df[vol_col].quantile(0.67)
                
                def assign_regime(vol):
                    if vol <= q33:
                        return 'Low_Vol'
                    elif vol <= q67:
                        return 'Medium_Vol'
                    else:
                        return 'High_Vol'
                
                df['Vol_Regime_Quantile'] = df[vol_col].apply(assign_regime)
            
            elif method == 'rolling':
                # Rolling percentile-based regimes
                df['Vol_Regime_Rolling'] = df[vol_col].rolling(100).apply(
                    lambda x: 'Low_Vol' if x.iloc[-1] <= x.quantile(0.33) 
                    else 'High_Vol' if x.iloc[-1] >= x.quantile(0.67) 
                    else 'Medium_Vol'
                )
            
            logger.info(f"Volatility regimes detected using {method}")
            return df
            
        except Exception as e:
            logger.error(f"Error detecting volatility regimes: {e}")
            return data
    
    def calculate_volatility_forecasts(self, data: pd.DataFrame, 
                                     vol_col: str = 'Volatility_20',
                                     horizons: List[int] = [1, 5, 10, 20]) -> pd.DataFrame:
        """Calculate simple volatility forecasts"""
        try:
            df = data.copy()
            
            for horizon in horizons:
                # Simple moving average forecast
                df[f'Vol_Forecast_MA_{horizon}'] = df[vol_col].rolling(horizon).mean().shift(1)
                
                # Exponential moving average forecast
                alpha = 2 / (horizon + 1)
                df[f'Vol_Forecast_EMA_{horizon}'] = df[vol_col].ewm(alpha=alpha).mean().shift(1)
                
                # Linear trend forecast
                df[f'Vol_Forecast_Trend_{horizon}'] = df[vol_col].rolling(horizon).apply(
                    lambda x: x.iloc[-1] + (x.iloc[-1] - x.iloc[0]) / len(x) if len(x) > 1 else x.iloc[-1]
                ).shift(1)
            
            logger.info(f"Volatility forecasts calculated for horizons: {horizons}")
            return df
            
        except Exception as e:
            logger.error(f"Error calculating volatility forecasts: {e}")
            return data

class VolatilityAnalyzer:
    """Advanced volatility analysis and statistics"""
    
    def __init__(self):
        logger.info("VolatilityAnalyzer initialized")
    
    def analyze_volatility_clustering(self, returns: pd.Series) -> Dict[str, Any]:
        """Analyze volatility clustering using Ljung-Box test"""
        try:
            from scipy import stats
            
            # Calculate squared returns
            returns_squared = returns ** 2
            
            # Ljung-Box test for autocorrelation
            ljung_box_stat, ljung_box_pvalue = stats.acorr_ljungbox(returns_squared, lags=10, return_df=False)
            
            # ARCH test
            arch_stat, arch_pvalue = self._arch_test(returns)
            
            analysis = {
                'ljung_box_statistic': ljung_box_stat,
                'ljung_box_pvalue': ljung_box_pvalue,
                'arch_statistic': arch_stat,
                'arch_pvalue': arch_pvalue,
                'volatility_clustering_present': ljung_box_pvalue < 0.05,
                'arch_effects_present': arch_pvalue < 0.05
            }
            
            logger.info(f"Volatility clustering analysis completed. Clustering present: {analysis['volatility_clustering_present']}")
            return analysis
            
        except Exception as e:
            logger.error(f"Error analyzing volatility clustering: {e}")
            return {'error': str(e)}
    
    def _arch_test(self, returns: pd.Series, lags: int = 5) -> Tuple[float, float]:
        """ARCH test for heteroscedasticity"""
        try:
            from scipy import stats
            
            # Calculate squared returns
            returns_squared = returns ** 2
            
            # Remove NaN values
            returns_squared = returns_squared.dropna()
            
            if len(returns_squared) < lags + 1:
                return np.nan, np.nan
            
            # Create lagged variables
            X = np.column_stack([returns_squared.shift(i).values for i in range(1, lags + 1)])
            y = returns_squared.values[lags:]
            X = X[lags:]
            
            # Remove rows with NaN
            valid_mask = ~(np.isnan(X).any(axis=1) | np.isnan(y))
            X = X[valid_mask]
            y = y[valid_mask]
            
            if len(X) == 0:
                return np.nan, np.nan
            
            # Add constant term
            X = np.column_stack([np.ones(len(X)), X])
            
            # OLS regression
            try:
                beta = np.linalg.lstsq(X, y, rcond=None)[0]
                residuals = y - X @ beta
                
                # Calculate R-squared
                ss_res = np.sum(residuals ** 2)
                ss_tot = np.sum((y - np.mean(y)) ** 2)
                r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
                
                # LM test statistic
                n = len(y)
                lm_stat = n * r_squared
                
                # Chi-square test
                p_value = 1 - stats.chi2.cdf(lm_stat, lags)
                
                return lm_stat, p_value
                
            except np.linalg.LinAlgError:
                return np.nan, np.nan
                
        except Exception as e:
            logger.error(f"Error in ARCH test: {e}")
            return np.nan, np.nan
    
    def calculate_volatility_risk_metrics(self, returns: pd.Series) -> Dict[str, Any]:
        """Calculate volatility-based risk metrics"""
        try:
            # Value at Risk (VaR)
            var_95 = np.percentile(returns, 5)
            var_99 = np.percentile(returns, 1)
            
            # Expected Shortfall (Conditional VaR)
            es_95 = returns[returns <= var_95].mean()
            es_99 = returns[returns <= var_99].mean()
            
            # Maximum Drawdown
            cumulative_returns = (1 + returns).cumprod()
            running_max = cumulative_returns.expanding().max()
            drawdown = (cumulative_returns - running_max) / running_max
            max_drawdown = drawdown.min()
            
            # Volatility risk metrics
            vol_risk_metrics = {
                'var_95': var_95,
                'var_99': var_99,
                'expected_shortfall_95': es_95,
                'expected_shortfall_99': es_99,
                'max_drawdown': max_drawdown,
                'volatility': returns.std(),
                'sharpe_ratio': returns.mean() / returns.std() if returns.std() != 0 else 0,
                'skewness': returns.skew(),
                'kurtosis': returns.kurtosis()
            }
            
            logger.info("Volatility risk metrics calculated")
            return vol_risk_metrics
            
        except Exception as e:
            logger.error(f"Error calculating volatility risk metrics: {e}")
            return {'error': str(e)}
    
    def plot_volatility_analysis(self, data: pd.DataFrame, 
                               price_col: str = 'Close',
                               return_col: str = 'Returns',
                               vol_col: str = 'Volatility_20',
                               save_path: str = None) -> List[str]:
        """Create comprehensive volatility analysis plots"""
        try:
            plot_files = []
            
            # 1. Price, Returns, and Volatility
            fig, axes = plt.subplots(3, 1, figsize=(15, 12))
            
            # Price plot
            axes[0].plot(data.index, data[price_col], linewidth=1, alpha=0.8)
            axes[0].set_title('Price Time Series', fontsize=14, fontweight='bold')
            axes[0].set_ylabel('Price')
            axes[0].grid(True, alpha=0.3)
            
            # Returns plot
            axes[1].plot(data.index, data[return_col], linewidth=0.8, alpha=0.7, color='blue')
            axes[1].axhline(y=0, color='red', linestyle='--', alpha=0.5)
            axes[1].set_title('Returns Time Series', fontsize=14, fontweight='bold')
            axes[1].set_ylabel('Returns')
            axes[1].grid(True, alpha=0.3)
            
            # Volatility plot
            axes[2].plot(data.index, data[vol_col], linewidth=1, alpha=0.8, color='green')
            axes[2].set_title('Volatility Time Series', fontsize=14, fontweight='bold')
            axes[2].set_ylabel('Volatility')
            axes[2].set_xlabel('Date')
            axes[2].grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            if save_path:
                plot_file = f"{save_path}/volatility_time_series_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                plot_files.append(plot_file)
            
            plt.close()
            
            # 2. Volatility Distribution
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            
            # Volatility histogram
            axes[0, 0].hist(data[vol_col].dropna(), bins=50, alpha=0.7, density=True)
            axes[0, 0].set_title('Volatility Distribution')
            axes[0, 0].set_xlabel('Volatility')
            axes[0, 0].set_ylabel('Density')
            axes[0, 0].grid(True, alpha=0.3)
            
            # Returns vs Volatility scatter
            axes[0, 1].scatter(data[return_col], data[vol_col], alpha=0.5, s=1)
            axes[0, 1].set_title('Returns vs Volatility')
            axes[0, 1].set_xlabel('Returns')
            axes[0, 1].set_ylabel('Volatility')
            axes[0, 1].grid(True, alpha=0.3)
            
            # Volatility autocorrelation
            vol_autocorr = data[vol_col].autocorr(lag=1)
            axes[1, 0].bar(['Lag 1'], [vol_autocorr], alpha=0.7)
            axes[1, 0].set_title('Volatility Autocorrelation')
            axes[1, 0].set_ylabel('Autocorrelation')
            axes[1, 0].grid(True, alpha=0.3)
            
            # Volatility regime distribution
            if 'Vol_Regime' in data.columns:
                regime_counts = data['Vol_Regime'].value_counts()
                axes[1, 1].pie(regime_counts.values, labels=regime_counts.index, autopct='%1.1f%%')
                axes[1, 1].set_title('Volatility Regime Distribution')
            else:
                axes[1, 1].text(0.5, 0.5, 'No Regime Data', ha='center', va='center', transform=axes[1, 1].transAxes)
                axes[1, 1].set_title('Volatility Regime Distribution')
            
            plt.tight_layout()
            
            if save_path:
                plot_file = f"{save_path}/volatility_distribution_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
                plt.savefig(plot_file, dpi=300, bbox_inches='tight')
                plot_files.append(plot_file)
            
            plt.close()
            
            logger.info(f"Volatility analysis plots created: {len(plot_files)} files")
            return plot_files
            
        except Exception as e:
            logger.error(f"Error creating volatility plots: {e}")
            return []

def main():
    """Test volatility utilities"""
    print("🧪 Testing Volatility Utilities...")
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=1000, freq='D')
    prices = 100 * np.cumprod(1 + np.random.normal(0, 0.02, 1000))
    
    data = pd.DataFrame({
        'Date': dates,
        'Close': prices,
        'Returns': np.random.normal(0, 0.02, 1000)
    })
    
    # Test feature engineer
    engineer = VolatilityFeatureEngineer()
    data_with_features = engineer.calculate_volatility_features(data)
    print(f"✅ Features calculated: {len([col for col in data_with_features.columns if 'Vol' in col])} volatility features")
    
    # Test analyzer
    analyzer = VolatilityAnalyzer()
    risk_metrics = analyzer.calculate_volatility_risk_metrics(data['Returns'])
    print(f"✅ Risk metrics calculated: {len(risk_metrics)} metrics")
    
    print("🎉 Volatility utilities test completed!")

if __name__ == "__main__":
    main()




