"""
Drift Detector - Statistical and ML-based drift detection.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=UserWarning)


class DriftDetector:
    """Detects data and concept drift using multiple statistical tests."""
    
    def __init__(
        self,
        psi_threshold: float = 0.2,
        ks_threshold: float = 0.05,
        performance_threshold: float = 0.15,
        warmup_days: int = 7
    ):
        self.psi_threshold = psi_threshold
        self.ks_threshold = ks_threshold
        self.performance_threshold = performance_threshold
        self.warmup_days = warmup_days
        
        # Store reference distributions
        self.reference_data = {}
        self.baseline_performance = {}
        
    def set_reference_data(self, data: pd.DataFrame, performance_metrics: Dict[str, float]) -> None:
        """Set reference data for drift detection."""
        self.reference_data = data.copy()
        self.baseline_performance = performance_metrics.copy()
        logger.info(f"Set reference data with {len(data)} samples and {len(data.columns)} features")
    
    def detect_data_drift(
        self,
        current_data: pd.DataFrame,
        features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Detect data drift using PSI and KS tests."""
        if self.reference_data.empty:
            logger.warning("No reference data set. Cannot detect drift.")
            return {"drift_detected": False, "reason": "no_reference_data"}
        
        if features is None:
            # Use numeric columns only
            features = current_data.select_dtypes(include=[np.number]).columns.tolist()
        
        drift_results = {
            "drift_detected": False,
            "drift_type": "data",
            "features_with_drift": [],
            "psi_scores": {},
            "ks_pvalues": {},
            "overall_drift_score": 0.0,
            "severity": "none"
        }
        
        drift_count = 0
        total_psi = 0.0
        
        for feature in features:
            if feature not in self.reference_data.columns:
                logger.warning(f"Feature {feature} not in reference data")
                continue
            
            # Get reference and current values
            ref_values = self.reference_data[feature].dropna()
            curr_values = current_data[feature].dropna()
            
            if len(ref_values) == 0 or len(curr_values) == 0:
                logger.warning(f"Insufficient data for feature {feature}")
                continue
            
            # PSI calculation
            psi_score = self._calculate_psi(ref_values, curr_values)
            drift_results["psi_scores"][feature] = psi_score
            
            # KS test
            ks_stat, ks_pvalue = stats.ks_2samp(ref_values, curr_values)
            drift_results["ks_pvalues"][feature] = ks_pvalue
            
            # Determine if this feature has drifted
            feature_drifted = (
                psi_score > self.psi_threshold or
                ks_pvalue < self.ks_threshold
            )
            
            if feature_drifted:
                drift_count += 1
                drift_results["features_with_drift"].append({
                    "feature": feature,
                    "psi_score": psi_score,
                    "ks_pvalue": ks_pvalue,
                    "severity": self._get_drift_severity(psi_score, ks_pvalue)
                })
            
            total_psi += psi_score
        
        # Overall drift assessment
        if drift_count > 0:
            drift_results["drift_detected"] = True
            drift_results["overall_drift_score"] = total_psi / len(features)
            drift_results["severity"] = self._get_overall_severity(drift_count, len(features))
        
        logger.info(f"Data drift detection: {drift_count}/{len(features)} features drifted")
        return drift_results
    
    def detect_concept_drift(
        self,
        current_performance: Dict[str, float],
        current_data: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Detect concept drift using performance degradation."""
        if not self.baseline_performance:
            logger.warning("No baseline performance set. Cannot detect concept drift.")
            return {"drift_detected": False, "reason": "no_baseline_performance"}
        
        drift_results = {
            "drift_detected": False,
            "drift_type": "concept",
            "performance_degradation": {},
            "overall_degradation": 0.0,
            "severity": "none"
        }
        
        total_degradation = 0.0
        metrics_with_drift = 0
        
        for metric, current_value in current_performance.items():
            if metric not in self.baseline_performance:
                logger.warning(f"Metric {metric} not in baseline performance")
                continue
            
            baseline_value = self.baseline_performance[metric]
            
            # Calculate relative degradation
            if baseline_value != 0:
                degradation = abs(current_value - baseline_value) / abs(baseline_value)
            else:
                degradation = abs(current_value)
            
            drift_results["performance_degradation"][metric] = {
                "baseline": baseline_value,
                "current": current_value,
                "degradation": degradation,
                "degraded": degradation > self.performance_threshold
            }
            
            if degradation > self.performance_threshold:
                metrics_with_drift += 1
            
            total_degradation += degradation
        
        # Overall concept drift assessment
        if metrics_with_drift > 0:
            drift_results["drift_detected"] = True
            drift_results["overall_degradation"] = total_degradation / len(current_performance)
            drift_results["severity"] = self._get_performance_severity(metrics_with_drift, len(current_performance))
        
        logger.info(f"Concept drift detection: {metrics_with_drift}/{len(current_performance)} metrics degraded")
        return drift_results
    
    def detect_multivariate_drift(
        self,
        current_data: pd.DataFrame,
        features: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """Detect multivariate drift using classifier-based approach."""
        if self.reference_data.empty:
            logger.warning("No reference data set. Cannot detect multivariate drift.")
            return {"drift_detected": False, "reason": "no_reference_data"}
        
        if features is None:
            features = current_data.select_dtypes(include=[np.number]).columns.tolist()
        
        # Prepare data
        ref_data = self.reference_data[features].dropna()
        curr_data = current_data[features].dropna()
        
        if len(ref_data) < 100 or len(curr_data) < 100:
            logger.warning("Insufficient data for multivariate drift detection")
            return {"drift_detected": False, "reason": "insufficient_data"}
        
        # Create labels: 0 for reference, 1 for current
        ref_labels = np.zeros(len(ref_data))
        curr_labels = np.ones(len(curr_data))
        
        # Combine data
        X = pd.concat([ref_data, curr_data], ignore_index=True)
        y = np.concatenate([ref_labels, curr_labels])
        
        # Train classifier
        try:
            from sklearn.ensemble import RandomForestClassifier
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
            
            clf = RandomForestClassifier(n_estimators=100, random_state=42)
            clf.fit(X_train, y_train)
            
            # Calculate drift score (AUC)
            y_pred_proba = clf.predict_proba(X_test)[:, 1]
            drift_score = roc_auc_score(y_test, y_pred_proba)
            
            # Feature importance for drift
            feature_importance = dict(zip(features, clf.feature_importances_))
            
            drift_results = {
                "drift_detected": drift_score > 0.7,  # Threshold for multivariate drift
                "drift_type": "multivariate",
                "drift_score": drift_score,
                "feature_importance": feature_importance,
                "severity": self._get_multivariate_severity(drift_score)
            }
            
            logger.info(f"Multivariate drift detection: score={drift_score:.3f}")
            return drift_results
            
        except Exception as e:
            logger.error(f"Failed multivariate drift detection: {e}")
            return {"drift_detected": False, "reason": f"error: {str(e)}"}
    
    def detect_outliers(
        self,
        current_data: pd.DataFrame,
        features: Optional[List[str]] = None,
        contamination: float = 0.1
    ) -> Dict[str, Any]:
        """Detect outliers using Isolation Forest."""
        if features is None:
            features = current_data.select_dtypes(include=[np.number]).columns.tolist()
        
        data = current_data[features].dropna()
        
        if len(data) < 50:
            logger.warning("Insufficient data for outlier detection")
            return {"outliers_detected": False, "reason": "insufficient_data"}
        
        try:
            iso_forest = IsolationForest(contamination=contamination, random_state=42)
            outlier_labels = iso_forest.fit_predict(data)
            
            outlier_count = np.sum(outlier_labels == -1)
            outlier_rate = outlier_count / len(data)
            
            outlier_results = {
                "outliers_detected": outlier_rate > contamination * 2,  # Double the expected rate
                "outlier_count": int(outlier_count),
                "outlier_rate": float(outlier_rate),
                "expected_rate": contamination,
                "severity": self._get_outlier_severity(outlier_rate, contamination)
            }
            
            logger.info(f"Outlier detection: {outlier_count}/{len(data)} outliers ({outlier_rate:.3f})")
            return outlier_results
            
        except Exception as e:
            logger.error(f"Failed outlier detection: {e}")
            return {"outliers_detected": False, "reason": f"error: {str(e)}"}
    
    def _calculate_psi(self, reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
        """Calculate Population Stability Index."""
        try:
            # Create bins based on reference data
            _, bin_edges = pd.qcut(reference, bins, retbins=True, duplicates='drop')
            
            # Handle edge case where all values are the same
            if len(bin_edges) <= 2:
                return 0.0
            
            # Calculate PSI
            ref_counts, _ = np.histogram(reference, bins=bin_edges)
            curr_counts, _ = np.histogram(current, bins=bin_edges)
            
            # Avoid division by zero
            ref_counts = ref_counts + 1e-6
            curr_counts = curr_counts + 1e-6
            
            ref_props = ref_counts / ref_counts.sum()
            curr_props = curr_counts / curr_counts.sum()
            
            psi = np.sum((curr_props - ref_props) * np.log(curr_props / ref_props))
            return float(psi)
            
        except Exception as e:
            logger.error(f"Failed to calculate PSI: {e}")
            return 0.0
    
    def _get_drift_severity(self, psi_score: float, ks_pvalue: float) -> str:
        """Determine drift severity based on PSI and KS test."""
        if psi_score > 0.5 or ks_pvalue < 0.01:
            return "critical"
        elif psi_score > 0.3 or ks_pvalue < 0.05:
            return "high"
        elif psi_score > 0.2 or ks_pvalue < 0.1:
            return "medium"
        else:
            return "low"
    
    def _get_overall_severity(self, drift_count: int, total_features: int) -> str:
        """Determine overall drift severity."""
        drift_ratio = drift_count / total_features
        
        if drift_ratio > 0.3:
            return "critical"
        elif drift_ratio > 0.2:
            return "high"
        elif drift_ratio > 0.1:
            return "medium"
        else:
            return "low"
    
    def _get_performance_severity(self, degraded_metrics: int, total_metrics: int) -> str:
        """Determine performance degradation severity."""
        degradation_ratio = degraded_metrics / total_metrics
        
        if degradation_ratio > 0.5:
            return "critical"
        elif degradation_ratio > 0.3:
            return "high"
        elif degradation_ratio > 0.2:
            return "medium"
        else:
            return "low"
    
    def _get_multivariate_severity(self, drift_score: float) -> str:
        """Determine multivariate drift severity."""
        if drift_score > 0.9:
            return "critical"
        elif drift_score > 0.8:
            return "high"
        elif drift_score > 0.7:
            return "medium"
        else:
            return "low"
    
    def _get_outlier_severity(self, outlier_rate: float, expected_rate: float) -> str:
        """Determine outlier severity."""
        ratio = outlier_rate / expected_rate
        
        if ratio > 3:
            return "critical"
        elif ratio > 2:
            return "high"
        elif ratio > 1.5:
            return "medium"
        else:
            return "low"
    
    def should_trigger_retrain(
        self,
        data_drift_result: Dict[str, Any],
        concept_drift_result: Dict[str, Any],
        days_since_deploy: int
    ) -> Tuple[bool, str]:
        """Determine if retraining should be triggered."""
        # Check warmup period
        if days_since_deploy < self.warmup_days:
            return False, f"Still in warmup period ({days_since_deploy}/{self.warmup_days} days)"
        
        # Check for critical drift
        if (data_drift_result.get("severity") == "critical" or
            concept_drift_result.get("severity") == "critical"):
            return True, "Critical drift detected"
        
        # Check for combined drift
        data_drifted = data_drift_result.get("drift_detected", False)
        concept_drifted = concept_drift_result.get("drift_detected", False)
        
        if data_drifted and concept_drifted:
            return True, "Both data and concept drift detected"
        
        # Check for high severity drift
        if (data_drift_result.get("severity") in ["high", "critical"] or
            concept_drift_result.get("severity") in ["high", "critical"]):
            return True, "High severity drift detected"
        
        return False, "No significant drift detected"


class OnlineDriftDetector:
    """Online drift detection using ADWIN and EDDM."""
    
    def __init__(self, delta: float = 0.002):
        self.delta = delta
        self.adwin_instances = {}
        self.eddm_instances = {}
        
    def update(self, feature: str, value: float) -> Dict[str, Any]:
        """Update online drift detector with new value."""
        result = {"drift_detected": False, "feature": feature}
        
        # ADWIN (Adaptive Windowing)
        if feature not in self.adwin_instances:
            try:
                from skmultiflow.drift_detection import ADWIN
                self.adwin_instances[feature] = ADWIN(delta=self.delta)
            except ImportError:
                logger.warning("scikit-multiflow not available for ADWIN")
                return result
        
        adwin = self.adwin_instances[feature]
        adwin.add_element(value)
        
        if adwin.detected_change():
            result["drift_detected"] = True
            result["drift_type"] = "adwin"
            result["change_point"] = adwin.get_info()
        
        # EDDM (Early Drift Detection Method)
        if feature not in self.eddm_instances:
            try:
                from skmultiflow.drift_detection import EDDM
                self.eddm_instances[feature] = EDDM()
            except ImportError:
                logger.warning("scikit-multiflow not available for EDDM")
                return result
        
        eddm = self.eddm_instances[feature]
        eddm.add_element(value)
        
        if eddm.detected_change():
            result["drift_detected"] = True
            result["drift_type"] = "eddm"
            result["change_point"] = eddm.get_info()
        
        return result


