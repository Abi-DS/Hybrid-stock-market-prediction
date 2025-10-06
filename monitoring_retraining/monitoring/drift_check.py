"""
Drift Check CLI - Command line tool to perform drift checks.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import yaml

from drift_detector import DriftDetector
from alert_manager import AlertManager

logger = logging.getLogger(__name__)


def setup_logging(level: str = "INFO") -> None:
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('monitoring_retraining/logs/drift_check.log')
        ]
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        return config
    except Exception as e:
        logger.error(f"Failed to load config from {config_path}: {e}")
        sys.exit(1)


def load_reference_data(data_path: str) -> pd.DataFrame:
    """Load reference data for drift detection."""
    try:
        if data_path.endswith('.csv'):
            return pd.read_csv(data_path)
        elif data_path.endswith('.parquet'):
            return pd.read_parquet(data_path)
        else:
            logger.error(f"Unsupported file format: {data_path}")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to load reference data from {data_path}: {e}")
        sys.exit(1)


def load_current_data(data_path: str) -> pd.DataFrame:
    """Load current data for drift detection."""
    try:
        if data_path.endswith('.csv'):
            return pd.read_csv(data_path)
        elif data_path.endswith('.parquet'):
            return pd.read_parquet(data_path)
        else:
            logger.error(f"Unsupported file format: {data_path}")
            sys.exit(1)
    except Exception as e:
        logger.error(f"Failed to load current data from {data_path}: {e}")
        sys.exit(1)


def run_drift_check(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    config: Dict[str, Any],
    output_dir: str = "monitoring_retraining/outputs"
) -> Dict[str, Any]:
    """Run comprehensive drift check."""
    
    # Initialize drift detector
    detector = DriftDetector(
        psi_threshold=config.get('drift_thresholds', {}).get('psi', 0.2),
        ks_threshold=config.get('drift_thresholds', {}).get('ks', 0.05),
        performance_threshold=config.get('drift_thresholds', {}).get('performance', 0.15),
        warmup_days=config.get('warmup_days', 7)
    )
    
    # Set reference data
    detector.set_reference_data(reference_data, config.get('baseline_performance', {}))
    
    # Run drift detection
    results = {
        "timestamp": pd.Timestamp.now().isoformat(),
        "reference_samples": len(reference_data),
        "current_samples": len(current_data),
        "drift_detected": False,
        "drift_results": {}
    }
    
    # Data drift detection
    logger.info("Running data drift detection...")
    data_drift = detector.detect_data_drift(
        current_data,
        features=config.get('features_to_monitor')
    )
    results["drift_results"]["data_drift"] = data_drift
    
    # Concept drift detection (if performance metrics available)
    if config.get('current_performance'):
        logger.info("Running concept drift detection...")
        concept_drift = detector.detect_concept_drift(
            config['current_performance']
        )
        results["drift_results"]["concept_drift"] = concept_drift
    
    # Multivariate drift detection
    logger.info("Running multivariate drift detection...")
    multivariate_drift = detector.detect_multivariate_drift(
        current_data,
        features=config.get('features_to_monitor')
    )
    results["drift_results"]["multivariate_drift"] = multivariate_drift
    
    # Outlier detection
    logger.info("Running outlier detection...")
    outliers = detector.detect_outliers(
        current_data,
        features=config.get('features_to_monitor'),
        contamination=config.get('outlier_contamination', 0.1)
    )
    results["drift_results"]["outliers"] = outliers
    
    # Determine overall drift status
    overall_drift = (
        data_drift.get('drift_detected', False) or
        concept_drift.get('drift_detected', False) or
        multivariate_drift.get('drift_detected', False) or
        outliers.get('outliers_detected', False)
    )
    
    results["drift_detected"] = overall_drift
    
    # Check if retraining should be triggered
    days_since_deploy = config.get('days_since_deploy', 0)
    should_retrain, retrain_reason = detector.should_trigger_retrain(
        data_drift,
        concept_drift,
        days_since_deploy
    )
    
    results["should_retrain"] = should_retrain
    results["retrain_reason"] = retrain_reason
    
    # Save results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    results_file = output_path / f"drift_check_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    logger.info(f"Drift check results saved to {results_file}")
    
    return results


def send_alerts(
    results: Dict[str, Any],
    config: Dict[str, Any]
) -> None:
    """Send alerts based on drift check results."""
    
    # Initialize alert manager
    alert_config = config.get('alerts', {})
    alert_manager = AlertManager(
        slack_webhook_url=alert_config.get('slack_webhook_url'),
        email_config=alert_config.get('email'),
        webhook_urls=alert_config.get('webhook_urls', [])
    )
    
    # Check for drift alerts
    drift_results = results.get('drift_results', {})
    
    # Data drift alert
    data_drift = drift_results.get('data_drift', {})
    if data_drift.get('drift_detected', False):
        features = [f['feature'] for f in data_drift.get('features_with_drift', [])]
        severity = data_drift.get('severity', 'medium')
        drift_scores = data_drift.get('psi_scores', {})
        
        alert_manager.send_drift_alert(
            drift_type="data",
            features=features,
            severity=severity,
            drift_scores=drift_scores
        )
    
    # Concept drift alert
    concept_drift = drift_results.get('concept_drift', {})
    if concept_drift.get('drift_detected', False):
        performance_degradation = concept_drift.get('performance_degradation', {})
        
        for metric, details in performance_degradation.items():
            if details.get('degraded', False):
                alert_manager.send_performance_alert(
                    model=config.get('model_name', 'unknown'),
                    version=config.get('model_version', 'unknown'),
                    metric=metric,
                    current_value=details['current'],
                    baseline_value=details['baseline'],
                    degradation=details['degradation']
                )
    
    # Retraining alert
    if results.get('should_retrain', False):
        alert_manager.send_retrain_alert(
            trigger_reason=results.get('retrain_reason', 'Unknown'),
            retrain_status="recommended",
            model_info={
                "model": config.get('model_name', 'unknown'),
                "version": config.get('model_version', 'unknown'),
                "drift_detected": results.get('drift_detected', False)
            }
        )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Drift Check CLI")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--reference-data",
        required=True,
        help="Path to reference data file (CSV or Parquet)"
    )
    parser.add_argument(
        "--current-data",
        required=True,
        help="Path to current data file (CSV or Parquet)"
    )
    parser.add_argument(
        "--output-dir",
        default="monitoring_retraining/outputs",
        help="Output directory for results"
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    parser.add_argument(
        "--no-alerts",
        action="store_true",
        help="Skip sending alerts"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Load configuration
    config = load_config(args.config)
    
    # Load data
    logger.info("Loading reference data...")
    reference_data = load_reference_data(args.reference_data)
    
    logger.info("Loading current data...")
    current_data = load_current_data(args.current_data)
    
    # Run drift check
    logger.info("Starting drift check...")
    results = run_drift_check(
        reference_data,
        current_data,
        config,
        args.output_dir
    )
    
    # Print summary
    print("\n" + "="*50)
    print("DRIFT CHECK SUMMARY")
    print("="*50)
    print(f"Reference samples: {results['reference_samples']}")
    print(f"Current samples: {results['current_samples']}")
    print(f"Drift detected: {results['drift_detected']}")
    print(f"Should retrain: {results['should_retrain']}")
    
    if results['drift_detected']:
        print("\nDrift Details:")
        drift_results = results['drift_results']
        
        if drift_results.get('data_drift', {}).get('drift_detected'):
            data_drift = drift_results['data_drift']
            print(f"  - Data drift: {data_drift['severity']} severity")
            print(f"  - Features with drift: {len(data_drift.get('features_with_drift', []))}")
        
        if drift_results.get('concept_drift', {}).get('drift_detected'):
            print("  - Concept drift detected")
        
        if drift_results.get('multivariate_drift', {}).get('drift_detected'):
            print("  - Multivariate drift detected")
        
        if drift_results.get('outliers', {}).get('outliers_detected'):
            outliers = drift_results['outliers']
            print(f"  - Outliers detected: {outliers['outlier_count']} ({outliers['outlier_rate']:.1%})")
    
    if results['should_retrain']:
        print(f"\nRetrain reason: {results['retrain_reason']}")
    
    print("="*50)
    
    # Send alerts if not disabled
    if not args.no_alerts:
        logger.info("Sending alerts...")
        send_alerts(results, config)
    
    # Exit with appropriate code
    if results['drift_detected']:
        sys.exit(1)  # Drift detected
    else:
        sys.exit(0)  # No drift


if __name__ == "__main__":
    main()


