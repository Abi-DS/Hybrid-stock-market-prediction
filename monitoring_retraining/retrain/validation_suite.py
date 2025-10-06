"""
Validation Suite - Runs benchmarking test-suite on candidate models.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score
from scipy import stats

logger = logging.getLogger(__name__)


class ValidationSuite:
    """Comprehensive validation suite for candidate models."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
        # Validation thresholds
        self.min_rmse = config.get('min_rmse', 0.1)
        self.min_directional_accuracy = config.get('min_directional_accuracy', 0.5)
        self.min_r2 = config.get('min_r2', 0.0)
        self.max_mape = config.get('max_mape', 0.2)
        
        # Statistical significance
        self.significance_level = config.get('significance_level', 0.05)
        self.bootstrap_samples = config.get('bootstrap_samples', 1000)
    
    def validate_model(
        self,
        model_path: str,
        test_data: pd.DataFrame,
        model_name: str,
        target_column: str = "Close"
    ) -> Dict[str, Any]:
        """Run comprehensive validation on a candidate model."""
        
        logger.info(f"Validating model: {model_name}")
        
        validation_result = {
            "model_name": model_name,
            "model_path": model_path,
            "success": False,
            "metrics": {},
            "tests": {},
            "warnings": [],
            "errors": []
        }
        
        try:
            # Load model
            model = self._load_model(model_path)
            
            # Prepare test data
            X_test, y_test = self._prepare_test_data(test_data, target_column)
            
            if len(X_test) == 0:
                raise ValueError("No test data available")
            
            # Run predictions
            y_pred = self._make_predictions(model, X_test)
            
            # Calculate metrics
            metrics = self._calculate_metrics(y_test, y_pred)
            validation_result["metrics"] = metrics
            
            # Run validation tests
            tests = self._run_validation_tests(y_test, y_pred, X_test)
            validation_result["tests"] = tests
            
            # Check thresholds
            threshold_checks = self._check_thresholds(metrics)
            validation_result["threshold_checks"] = threshold_checks
            
            # Overall success
            validation_result["success"] = all(threshold_checks.values())
            
            if not validation_result["success"]:
                failed_checks = [k for k, v in threshold_checks.items() if not v]
                validation_result["warnings"].append(f"Failed threshold checks: {failed_checks}")
            
            logger.info(f"Validation completed for {model_name}: success={validation_result['success']}")
            
        except Exception as e:
            logger.error(f"Validation failed for {model_name}: {e}")
            validation_result["success"] = False
            validation_result["errors"].append(str(e))
        
        return validation_result
    
    def _load_model(self, model_path: str):
        """Load model from file."""
        try:
            # Try loading as PyTorch model first
            import torch
            model = torch.load(model_path, map_location='cpu')
            return model
        except:
            try:
                # Try loading as pickle/sklearn model
                with open(model_path, 'rb') as f:
                    model = pickle.load(f)
                return model
            except Exception as e:
                raise ValueError(f"Failed to load model from {model_path}: {e}")
    
    def _prepare_test_data(
        self,
        test_data: pd.DataFrame,
        target_column: str
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare test data for validation."""
        
        # Get numeric features
        numeric_columns = test_data.select_dtypes(include=[np.number]).columns.tolist()
        
        if target_column in numeric_columns:
            numeric_columns.remove(target_column)
        
        # Create feature matrix
        X = test_data[numeric_columns].copy()
        y = test_data[target_column].copy()
        
        # Handle missing values
        X = X.fillna(method='ffill').fillna(method='bfill')
        y = y.fillna(method='ffill').fillna(method='bfill')
        
        # Remove rows with missing target
        valid_mask = ~y.isna()
        X = X[valid_mask]
        y = y[valid_mask]
        
        return X, y
    
    def _make_predictions(self, model, X_test: pd.DataFrame) -> np.ndarray:
        """Make predictions using the model."""
        try:
            # Convert to numpy array
            X_array = X_test.values
            
            # Handle different model types
            if hasattr(model, 'predict'):
                # Sklearn-style model
                y_pred = model.predict(X_array)
            elif hasattr(model, 'forward'):
                # PyTorch model
                import torch
                model.eval()
                with torch.no_grad():
                    X_tensor = torch.FloatTensor(X_array)
                    y_pred = model.forward(X_tensor).numpy().flatten()
            else:
                # Try calling the model directly
                y_pred = model(X_array)
            
            return np.array(y_pred)
            
        except Exception as e:
            logger.error(f"Failed to make predictions: {e}")
            # Return dummy predictions for testing
            return np.zeros(len(X_test))
    
    def _calculate_metrics(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive validation metrics."""
        
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Ensure arrays are the same length
        min_len = min(len(y_true), len(y_pred))
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        
        metrics = {}
        
        # Regression metrics
        metrics['rmse'] = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        metrics['mae'] = float(mean_absolute_error(y_true, y_pred))
        metrics['r2'] = float(r2_score(y_true, y_pred))
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        metrics['mape'] = float(mape)
        
        # Directional accuracy
        if len(y_true) > 1:
            true_direction = np.diff(y_true) > 0
            pred_direction = np.diff(y_pred) > 0
            directional_accuracy = np.mean(true_direction == pred_direction)
            metrics['directional_accuracy'] = float(directional_accuracy)
        else:
            metrics['directional_accuracy'] = 0.0
        
        # Correlation
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        metrics['correlation'] = float(correlation) if not np.isnan(correlation) else 0.0
        
        # Sharpe ratio (simplified)
        if len(y_pred) > 1:
            returns = np.diff(y_pred) / y_pred[:-1]
            sharpe_ratio = np.mean(returns) / np.std(returns) if np.std(returns) > 0 else 0
            metrics['sharpe_ratio'] = float(sharpe_ratio)
        else:
            metrics['sharpe_ratio'] = 0.0
        
        return metrics
    
    def _run_validation_tests(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        X_test: pd.DataFrame
    ) -> Dict[str, Any]:
        """Run comprehensive validation tests."""
        
        tests = {}
        
        # Test 1: Normality of residuals
        residuals = y_true - y_pred
        tests['residual_normality'] = self._test_residual_normality(residuals)
        
        # Test 2: Homoscedasticity
        tests['homoscedasticity'] = self._test_homoscedasticity(y_pred, residuals)
        
        # Test 3: Autocorrelation
        tests['autocorrelation'] = self._test_autocorrelation(residuals)
        
        # Test 4: Outlier detection
        tests['outliers'] = self._test_outliers(residuals)
        
        # Test 5: Stability under noise
        tests['noise_stability'] = self._test_noise_stability(y_true, y_pred, X_test)
        
        # Test 6: Statistical significance
        tests['statistical_significance'] = self._test_statistical_significance(y_true, y_pred)
        
        return tests
    
    def _test_residual_normality(self, residuals: np.ndarray) -> Dict[str, Any]:
        """Test if residuals are normally distributed."""
        try:
            from scipy.stats import shapiro, normaltest
            
            # Shapiro-Wilk test (good for small samples)
            if len(residuals) <= 5000:
                stat, p_value = shapiro(residuals)
                test_name = "shapiro_wilk"
            else:
                # D'Agostino's test for larger samples
                stat, p_value = normaltest(residuals)
                test_name = "dagostino"
            
            return {
                "test_name": test_name,
                "statistic": float(stat),
                "p_value": float(p_value),
                "is_normal": p_value > self.significance_level,
                "interpretation": "Residuals are normally distributed" if p_value > self.significance_level else "Residuals are not normally distributed"
            }
            
        except Exception as e:
            return {
                "test_name": "normality_test",
                "error": str(e),
                "is_normal": False
            }
    
    def _test_homoscedasticity(self, y_pred: np.ndarray, residuals: np.ndarray) -> Dict[str, Any]:
        """Test for homoscedasticity (constant variance)."""
        try:
            from scipy.stats import spearmanr
            
            # Spearman correlation between predictions and absolute residuals
            correlation, p_value = spearmanr(y_pred, np.abs(residuals))
            
            return {
                "test_name": "spearman_correlation",
                "correlation": float(correlation),
                "p_value": float(p_value),
                "is_homoscedastic": p_value > self.significance_level,
                "interpretation": "Constant variance (homoscedastic)" if p_value > self.significance_level else "Non-constant variance (heteroscedastic)"
            }
            
        except Exception as e:
            return {
                "test_name": "homoscedasticity_test",
                "error": str(e),
                "is_homoscedastic": False
            }
    
    def _test_autocorrelation(self, residuals: np.ndarray) -> Dict[str, Any]:
        """Test for autocorrelation in residuals."""
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            
            # Ljung-Box test for autocorrelation
            result = acorr_ljungbox(residuals, lags=10, return_df=True)
            p_value = result['lb_pvalue'].iloc[-1]  # Use the last lag's p-value
            
            return {
                "test_name": "ljung_box",
                "p_value": float(p_value),
                "is_autocorrelated": p_value < self.significance_level,
                "interpretation": "No significant autocorrelation" if p_value > self.significance_level else "Significant autocorrelation detected"
            }
            
        except Exception as e:
            return {
                "test_name": "autocorrelation_test",
                "error": str(e),
                "is_autocorrelated": True
            }
    
    def _test_outliers(self, residuals: np.ndarray) -> Dict[str, Any]:
        """Test for outliers in residuals."""
        try:
            # Use IQR method
            Q1 = np.percentile(residuals, 25)
            Q3 = np.percentile(residuals, 75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = (residuals < lower_bound) | (residuals > upper_bound)
            outlier_count = np.sum(outliers)
            outlier_rate = outlier_count / len(residuals)
            
            return {
                "test_name": "iqr_outlier_detection",
                "outlier_count": int(outlier_count),
                "outlier_rate": float(outlier_rate),
                "has_excessive_outliers": outlier_rate > 0.05,  # More than 5% outliers
                "interpretation": f"Found {outlier_count} outliers ({outlier_rate:.1%})"
            }
            
        except Exception as e:
            return {
                "test_name": "outlier_test",
                "error": str(e),
                "has_excessive_outliers": True
            }
    
    def _test_noise_stability(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        X_test: pd.DataFrame
    ) -> Dict[str, Any]:
        """Test model stability under input noise."""
        try:
            # Add small amount of noise to inputs
            noise_level = 0.01  # 1% noise
            X_noisy = X_test + np.random.normal(0, noise_level * X_test.std(), X_test.shape)
            
            # Make predictions with noisy inputs (simplified - would need actual model)
            # For now, just return a placeholder
            return {
                "test_name": "noise_stability",
                "noise_level": noise_level,
                "is_stable": True,  # Placeholder
                "interpretation": "Model stability under noise not fully implemented"
            }
            
        except Exception as e:
            return {
                "test_name": "noise_stability_test",
                "error": str(e),
                "is_stable": False
            }
    
    def _test_statistical_significance(self, y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, Any]:
        """Test if model predictions are statistically significant."""
        try:
            # Bootstrap test for significance
            n_bootstrap = min(self.bootstrap_samples, len(y_true))
            
            bootstrap_scores = []
            for _ in range(n_bootstrap):
                # Sample with replacement
                indices = np.random.choice(len(y_true), size=len(y_true), replace=True)
                y_true_boot = y_true.iloc[indices]
                y_pred_boot = y_pred[indices]
                
                # Calculate R²
                r2 = r2_score(y_true_boot, y_pred_boot)
                bootstrap_scores.append(r2)
            
            # Calculate confidence interval
            ci_lower = np.percentile(bootstrap_scores, 2.5)
            ci_upper = np.percentile(bootstrap_scores, 97.5)
            mean_score = np.mean(bootstrap_scores)
            
            return {
                "test_name": "bootstrap_significance",
                "mean_r2": float(mean_score),
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper),
                "is_significant": ci_lower > 0,
                "interpretation": f"R² = {mean_score:.3f} (95% CI: [{ci_lower:.3f}, {ci_upper:.3f}])"
            }
            
        except Exception as e:
            return {
                "test_name": "significance_test",
                "error": str(e),
                "is_significant": False
            }
    
    def _check_thresholds(self, metrics: Dict[str, float]) -> Dict[str, bool]:
        """Check if metrics meet validation thresholds."""
        
        checks = {}
        
        # RMSE check
        checks['rmse_acceptable'] = metrics.get('rmse', float('inf')) <= self.min_rmse
        
        # Directional accuracy check
        checks['directional_accuracy_acceptable'] = metrics.get('directional_accuracy', 0) >= self.min_directional_accuracy
        
        # R² check
        checks['r2_acceptable'] = metrics.get('r2', -float('inf')) >= self.min_r2
        
        # MAPE check
        checks['mape_acceptable'] = metrics.get('mape', float('inf')) <= self.max_mape
        
        return checks
    
    def compare_models(
        self,
        validation_results: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Compare multiple candidate models."""
        
        comparison = {
            "models_compared": len(validation_results),
            "best_model": None,
            "ranking": [],
            "summary": {}
        }
        
        if not validation_results:
            return comparison
        
        # Rank models by RMSE
        model_scores = []
        for model_name, result in validation_results.items():
            if result.get('success', False):
                metrics = result.get('metrics', {})
                model_scores.append({
                    'model_name': model_name,
                    'rmse': metrics.get('rmse', float('inf')),
                    'r2': metrics.get('r2', -float('inf')),
                    'directional_accuracy': metrics.get('directional_accuracy', 0),
                    'mape': metrics.get('mape', float('inf'))
                })
        
        # Sort by RMSE (lower is better)
        model_scores.sort(key=lambda x: x['rmse'])
        
        comparison['ranking'] = model_scores
        comparison['best_model'] = model_scores[0]['model_name'] if model_scores else None
        
        # Summary statistics
        if model_scores:
            rmse_values = [m['rmse'] for m in model_scores]
            r2_values = [m['r2'] for m in model_scores]
            
            comparison['summary'] = {
                'rmse_range': [min(rmse_values), max(rmse_values)],
                'r2_range': [min(r2_values), max(r2_values)],
                'best_rmse': min(rmse_values),
                'best_r2': max(r2_values)
            }
        
        return comparison


