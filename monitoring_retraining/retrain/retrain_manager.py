"""
Retrain Manager - Orchestrates retraining jobs with gating checks.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from data_sampler import DataSampler
from validation_suite import ValidationSuite
from ..registry.model_registry_integration import ModelRegistry
from ..monitoring.alert_manager import AlertManager

logger = logging.getLogger(__name__)


class RetrainManager:
    """Orchestrates the complete retraining pipeline."""
    
    def __init__(
        self,
        config: Dict[str, Any],
        model_registry: Optional[ModelRegistry] = None,
        alert_manager: Optional[AlertManager] = None
    ):
        self.config = config
        self.model_registry = model_registry or ModelRegistry()
        self.alert_manager = alert_manager
        
        # Initialize components
        self.data_sampler = DataSampler(
            lookback_days=config.get('retrain', {}).get('lookback_days', 540),
            min_samples=config.get('retrain', {}).get('min_samples', 1000),
            test_size=config.get('retrain', {}).get('test_size', 0.2),
            val_size=config.get('retrain', {}).get('val_size', 0.2),
            random_seed=config.get('retrain', {}).get('random_seed', 42)
        )
        
        self.validation_suite = ValidationSuite(
            config.get('validation', {})
        )
        
        # Retraining settings
        self.retrain_config = config.get('retrain', {})
        self.gating_rules = config.get('gating_rules', {})
        
    def trigger_retrain(
        self,
        trigger_reason: str,
        trigger_mode: str = "manual",
        force: bool = False
    ) -> Dict[str, Any]:
        """Trigger retraining process."""
        
        logger.info(f"Starting retraining process - Reason: {trigger_reason}, Mode: {trigger_mode}")
        
        # Check cooldown period
        if not force and not self._check_cooldown():
            return {
                "success": False,
                "reason": "cooldown_period_active",
                "message": "Retraining is in cooldown period"
            }
        
        # Initialize retraining job
        job_id = f"retrain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        retrain_result = {
            "job_id": job_id,
            "trigger_reason": trigger_reason,
            "trigger_mode": trigger_mode,
            "start_time": datetime.now().isoformat(),
            "success": False,
            "stages": {}
        }
        
        try:
            # Stage 1: Data Preparation
            logger.info("Stage 1: Data preparation")
            data_result = self._prepare_training_data()
            retrain_result["stages"]["data_preparation"] = data_result
            
            if not data_result["success"]:
                raise Exception(f"Data preparation failed: {data_result['error']}")
            
            # Stage 2: Model Training
            logger.info("Stage 2: Model training")
            training_result = self._train_candidate_models(data_result["data_splits"])
            retrain_result["stages"]["model_training"] = training_result
            
            if not training_result["success"]:
                raise Exception(f"Model training failed: {training_result['error']}")
            
            # Stage 3: Model Validation
            logger.info("Stage 3: Model validation")
            validation_result = self._validate_candidate_models(
                training_result["candidate_models"],
                data_result["data_splits"]
            )
            retrain_result["stages"]["model_validation"] = validation_result
            
            if not validation_result["success"]:
                raise Exception(f"Model validation failed: {validation_result['error']}")
            
            # Stage 4: Gating and Promotion
            logger.info("Stage 4: Gating and promotion")
            promotion_result = self._evaluate_and_promote_candidates(
                validation_result["validation_results"]
            )
            retrain_result["stages"]["promotion"] = promotion_result
            
            if not promotion_result["success"]:
                raise Exception(f"Promotion failed: {promotion_result['error']}")
            
            # Success
            retrain_result["success"] = True
            retrain_result["end_time"] = datetime.now().isoformat()
            retrain_result["promoted_model"] = promotion_result.get("promoted_model")
            
            logger.info(f"Retraining completed successfully: {job_id}")
            
            # Send success alert
            if self.alert_manager:
                self.alert_manager.send_retrain_alert(
                    trigger_reason=trigger_reason,
                    retrain_status="completed",
                    model_info=promotion_result.get("promoted_model")
                )
            
        except Exception as e:
            logger.error(f"Retraining failed: {e}")
            retrain_result["success"] = False
            retrain_result["error"] = str(e)
            retrain_result["end_time"] = datetime.now().isoformat()
            
            # Send failure alert
            if self.alert_manager:
                self.alert_manager.send_retrain_alert(
                    trigger_reason=trigger_reason,
                    retrain_status="failed",
                    model_info={"error": str(e)}
                )
        
        # Save retraining results
        self._save_retrain_results(retrain_result)
        
        return retrain_result
    
    def _check_cooldown(self) -> bool:
        """Check if retraining is in cooldown period."""
        cooldown_days = self.retrain_config.get('cooldown_days', 1)
        
        # Check last retraining time
        last_retrain_file = Path("monitoring_retraining/logs/last_retrain.json")
        
        if not last_retrain_file.exists():
            return True
        
        try:
            with open(last_retrain_file, 'r') as f:
                last_retrain = json.load(f)
            
            last_time = datetime.fromisoformat(last_retrain['end_time'])
            time_since_last = datetime.now() - last_time
            
            if time_since_last.days < cooldown_days:
                logger.info(f"Retraining in cooldown: {time_since_last.days}/{cooldown_days} days")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to check cooldown: {e}")
            return True
    
    def _prepare_training_data(self) -> Dict[str, Any]:
        """Prepare training data using data sampler."""
        try:
            data_source = self.config.get('data_source', 'monitoring_retraining/logs')
            symbols = self.config.get('symbols', None)
            
            # Sample training data
            data_splits = self.data_sampler.sample_training_data(
                data_source=data_source,
                symbols=symbols
            )
            
            # Save data splits
            output_dir = Path("monitoring_retraining/outputs/retrain_data")
            saved_files = self.data_sampler.save_splits(
                data_splits,
                str(output_dir),
                prefix="retrain"
            )
            
            # Get data summary
            data_summary = {}
            for split_name, data in data_splits.items():
                data_summary[split_name] = self.data_sampler.get_data_summary(data)
            
            return {
                "success": True,
                "data_splits": data_splits,
                "saved_files": saved_files,
                "data_summary": data_summary
            }
            
        except Exception as e:
            logger.error(f"Data preparation failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _train_candidate_models(self, data_splits: Dict[str, Any]) -> Dict[str, Any]:
        """Train candidate models."""
        try:
            # Get training configuration
            models_to_train = self.retrain_config.get('models', ['lstm', 'transformer', 'cnn_lstm'])
            training_script = self.retrain_config.get('training_script', 'train_hybrid_models.py')
            
            # Prepare training command
            train_data_path = data_splits['train']
            val_data_path = data_splits['validation']
            
            # Save data to temporary files for training script
            temp_dir = Path("monitoring_retraining/temp")
            temp_dir.mkdir(parents=True, exist_ok=True)
            
            train_file = temp_dir / "train_data.csv"
            val_file = temp_dir / "val_data.csv"
            
            data_splits['train'].to_csv(train_file, index=False)
            data_splits['validation'].to_csv(val_file, index=False)
            
            # Run training script
            cmd = [
                sys.executable,
                training_script,
                "--train_data", str(train_file),
                "--val_data", str(val_file),
                "--models", ",".join(models_to_train),
                "--output_dir", "monitoring_retraining/outputs/candidate_models"
            ]
            
            logger.info(f"Running training command: {' '.join(cmd)}")
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.retrain_config.get('training_timeout', 3600)  # 1 hour timeout
            )
            
            if result.returncode != 0:
                raise Exception(f"Training failed: {result.stderr}")
            
            # Find trained models
            model_dir = Path("monitoring_retraining/outputs/candidate_models")
            candidate_models = {}
            
            for model_name in models_to_train:
                model_files = list(model_dir.glob(f"*{model_name}*.pth"))
                if model_files:
                    candidate_models[model_name] = {
                        "model_path": str(model_files[0]),
                        "training_log": result.stdout
                    }
            
            return {
                "success": True,
                "candidate_models": candidate_models,
                "training_log": result.stdout
            }
            
        except Exception as e:
            logger.error(f"Model training failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _validate_candidate_models(
        self,
        candidate_models: Dict[str, Any],
        data_splits: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate candidate models."""
        try:
            validation_results = {}
            
            for model_name, model_info in candidate_models.items():
                logger.info(f"Validating model: {model_name}")
                
                # Run validation suite
                validation_result = self.validation_suite.validate_model(
                    model_path=model_info["model_path"],
                    test_data=data_splits["test"],
                    model_name=model_name
                )
                
                validation_results[model_name] = validation_result
            
            return {
                "success": True,
                "validation_results": validation_results
            }
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _evaluate_and_promote_candidates(
        self,
        validation_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Evaluate candidates against gating rules and promote best model."""
        try:
            # Get current production model
            current_prod = self.model_registry.get_current()
            current_metrics = current_prod.get('metrics', {}) if current_prod else {}
            
            # Evaluate each candidate
            candidates_evaluated = []
            
            for model_name, validation_result in validation_results.items():
                if not validation_result.get('success', False):
                    continue
                
                candidate_metrics = validation_result.get('metrics', {})
                
                # Check gating rules
                passes_gating = self._check_gating_rules(
                    candidate_metrics,
                    current_metrics
                )
                
                candidates_evaluated.append({
                    "model_name": model_name,
                    "metrics": candidate_metrics,
                    "passes_gating": passes_gating,
                    "validation_result": validation_result
                })
            
            # Find best candidate
            best_candidate = None
            if candidates_evaluated:
                # Sort by primary metric (RMSE)
                candidates_evaluated.sort(
                    key=lambda x: x['metrics'].get('rmse', float('inf'))
                )
                
                # Find first candidate that passes gating
                for candidate in candidates_evaluated:
                    if candidate['passes_gating']:
                        best_candidate = candidate
                        break
            
            if not best_candidate:
                return {
                    "success": False,
                    "error": "No candidate models passed gating rules"
                }
            
            # Promote best candidate
            promotion_result = self._promote_candidate(best_candidate)
            
            return {
                "success": True,
                "promoted_model": promotion_result,
                "candidates_evaluated": len(candidates_evaluated),
                "best_candidate": best_candidate
            }
            
        except Exception as e:
            logger.error(f"Promotion evaluation failed: {e}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _check_gating_rules(
        self,
        candidate_metrics: Dict[str, float],
        current_metrics: Dict[str, float]
    ) -> bool:
        """Check if candidate model passes gating rules."""
        
        # Minimum performance thresholds
        min_rmse = self.gating_rules.get('min_rmse', 0.1)
        min_directional_accuracy = self.gating_rules.get('min_directional_accuracy', 0.5)
        min_r2 = self.gating_rules.get('min_r2', 0.0)
        
        # Check minimum thresholds
        if candidate_metrics.get('rmse', float('inf')) > min_rmse:
            logger.warning(f"Candidate RMSE {candidate_metrics.get('rmse')} > threshold {min_rmse}")
            return False
        
        if candidate_metrics.get('directional_accuracy', 0) < min_directional_accuracy:
            logger.warning(f"Candidate directional accuracy {candidate_metrics.get('directional_accuracy')} < threshold {min_directional_accuracy}")
            return False
        
        if candidate_metrics.get('r2', -float('inf')) < min_r2:
            logger.warning(f"Candidate R² {candidate_metrics.get('r2')} < threshold {min_r2}")
            return False
        
        # Check improvement over current model
        if current_metrics:
            improvement_threshold = self.gating_rules.get('improvement_threshold', 0.05)  # 5% improvement
            
            current_rmse = current_metrics.get('rmse', float('inf'))
            candidate_rmse = candidate_metrics.get('rmse', float('inf'))
            
            if current_rmse > 0:
                improvement = (current_rmse - candidate_rmse) / current_rmse
                if improvement < improvement_threshold:
                    logger.warning(f"Insufficient improvement: {improvement:.3f} < {improvement_threshold}")
                    return False
        
        return True
    
    def _promote_candidate(self, candidate: Dict[str, Any]) -> Dict[str, Any]:
        """Promote candidate model to production."""
        try:
            model_name = candidate['model_name']
            metrics = candidate['metrics']
            validation_result = candidate['validation_result']
            
            # Create model metadata
            model_metadata = {
                "model_name": model_name,
                "version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}",
                "metrics": metrics,
                "training_date": datetime.now().isoformat(),
                "validation_result": validation_result,
                "promoted_by": "retrain_manager",
                "promotion_reason": "automated_retraining"
            }
            
            # Register in model registry
            model_id = self.model_registry.register_candidate(
                model_path=validation_result.get('model_path'),
                metadata=model_metadata
            )
            
            # Promote to production
            self.model_registry.promote_to_prod(model_id)
            
            logger.info(f"Promoted model {model_name} to production: {model_id}")
            
            return {
                "model_id": model_id,
                "model_name": model_name,
                "version": model_metadata["version"],
                "metrics": metrics
            }
            
        except Exception as e:
            logger.error(f"Failed to promote candidate: {e}")
            raise
    
    def _save_retrain_results(self, retrain_result: Dict[str, Any]) -> None:
        """Save retraining results."""
        try:
            # Save detailed results
            results_dir = Path("monitoring_retraining/outputs/retrain_results")
            results_dir.mkdir(parents=True, exist_ok=True)
            
            results_file = results_dir / f"retrain_{retrain_result['job_id']}.json"
            with open(results_file, 'w') as f:
                json.dump(retrain_result, f, indent=2, default=str)
            
            # Update last retrain record
            last_retrain_file = Path("monitoring_retraining/logs/last_retrain.json")
            last_retrain_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(last_retrain_file, 'w') as f:
                json.dump({
                    "job_id": retrain_result['job_id'],
                    "success": retrain_result['success'],
                    "end_time": retrain_result['end_time'],
                    "trigger_reason": retrain_result['trigger_reason']
                }, f, indent=2)
            
            logger.info(f"Saved retraining results to {results_file}")
            
        except Exception as e:
            logger.error(f"Failed to save retraining results: {e}")


def main():
    """CLI entry point for retrain manager."""
    parser = argparse.ArgumentParser(description="Retrain Manager CLI")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to configuration YAML file"
    )
    parser.add_argument(
        "--trigger",
        choices=["auto", "manual", "scheduled"],
        default="manual",
        help="Trigger mode"
    )
    parser.add_argument(
        "--reason",
        default="manual_trigger",
        help="Reason for retraining"
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force retraining (ignore cooldown)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize retrain manager
    retrain_manager = RetrainManager(config)
    
    # Trigger retraining
    result = retrain_manager.trigger_retrain(
        trigger_reason=args.reason,
        trigger_mode=args.trigger,
        force=args.force
    )
    
    # Print results
    print("\n" + "="*50)
    print("RETRAINING RESULTS")
    print("="*50)
    print(f"Job ID: {result['job_id']}")
    print(f"Success: {result['success']}")
    print(f"Trigger: {result['trigger_reason']}")
    
    if result['success']:
        print(f"Promoted Model: {result.get('promoted_model', {}).get('model_name', 'N/A')}")
    else:
        print(f"Error: {result.get('error', 'Unknown error')}")
    
    print("="*50)
    
    # Exit with appropriate code
    sys.exit(0 if result['success'] else 1)


if __name__ == "__main__":
    main()


