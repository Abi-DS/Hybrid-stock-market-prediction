"""
Prefect Flows for Stock Market Monitoring & Retraining Pipeline

This module contains Prefect flows for:
1. Daily drift monitoring
2. Weekly retraining jobs
3. Model validation and promotion
4. Alert management

Requirements:
- prefect>=2.0.0
- prefect-kubernetes>=0.2.0
- prefect-postgres>=0.2.0
"""

from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import os
import sys

from prefect import flow, task, get_run_logger
from prefect.task_runners import ConcurrentTaskRunner
from prefect.blocks.system import Secret
from prefect.blocks.notifications import SlackWebhook
from prefect.deployments import Deployment
from prefect.server.schemas.schedules import CronSchedule
from prefect.kubernetes import KubernetesJob
from prefect.kubernetes.worker import KubernetesWorker

# Add monitoring_retraining to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from monitoring.drift_detector import DriftDetector
from monitoring.alert_manager import AlertManager
from retrain.retrain_manager import RetrainManager
from registry.model_registry_integration import ModelRegistryIntegration

# =============================================================================
# TASKS
# =============================================================================

@task(name="drift-detection", retries=2, retry_delay_seconds=300)
def detect_drift_task(
    reference_path: str,
    current_data_path: str,
    threshold: float = 0.1
) -> Dict[str, Any]:
    """Detect data drift between reference and current data"""
    logger = get_run_logger()
    
    try:
        detector = DriftDetector({
            'reference_data_path': reference_path,
            'data_path': current_data_path,
            'drift_threshold': threshold
        })
        
        drift_results = detector.detect_drift(
            reference_path=reference_path,
            current_data_path=current_data_path,
            threshold=threshold
        )
        
        logger.info(f"Drift detection completed. PSI: {drift_results.get('psi_score', 'N/A')}")
        return drift_results
        
    except Exception as e:
        logger.error(f"Drift detection failed: {str(e)}")
        raise

@task(name="send-drift-alerts", retries=1)
def send_drift_alerts_task(
    drift_results: Dict[str, Any],
    webhook_url: Optional[str] = None
) -> Dict[str, Any]:
    """Send alerts based on drift detection results"""
    logger = get_run_logger()
    
    try:
        if drift_results.get('needs_retraining', False):
            alert_manager = AlertManager({
                'alert_webhook': webhook_url or ""
            })
            
            alert_result = alert_manager.send_alert(
                severity='high',
                message=f"Data drift detected. PSI: {drift_results.get('psi_score', 0):.3f}",
                details=drift_results
            )
            
            logger.info("Drift alert sent successfully")
            return alert_result
        else:
            logger.info("No drift detected, no alerts needed")
            return {'status': 'no_alert_needed'}
            
    except Exception as e:
        logger.error(f"Failed to send drift alert: {str(e)}")
        raise

@task(name="retrain-model", retries=1, retry_delay_seconds=600)
def retrain_model_task(
    config: Dict[str, Any],
    force_retrain: bool = False
) -> Dict[str, Any]:
    """Execute model retraining"""
    logger = get_run_logger()
    
    try:
        retrain_manager = RetrainManager(config)
        
        if force_retrain or retrain_manager.should_retrain():
            logger.info("Starting model retraining...")
            retrain_results = retrain_manager.execute_retraining()
            logger.info("Model retraining completed successfully")
            return retrain_results
        else:
            logger.info("No retraining needed")
            return {'status': 'skipped', 'reason': 'No retraining needed'}
            
    except Exception as e:
        logger.error(f"Model retraining failed: {str(e)}")
        raise

@task(name="validate-candidate-model", retries=1)
def validate_candidate_model_task(
    retrain_results: Dict[str, Any],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Validate the newly trained candidate model"""
    logger = get_run_logger()
    
    try:
        if retrain_results.get('status') == 'success':
            from retrain.validation_suite import ValidationSuite
            validator = ValidationSuite(config)
            
            validation_results = validator.validate_candidate(
                model_path=retrain_results['model_path'],
                test_data_path=retrain_results['test_data_path']
            )
            
            logger.info(f"Model validation completed. Status: {validation_results.get('status')}")
            return validation_results
        else:
            logger.info("No candidate model to validate")
            return {'status': 'skipped', 'reason': 'No candidate model to validate'}
            
    except Exception as e:
        logger.error(f"Model validation failed: {str(e)}")
        raise

@task(name="promote-model", retries=1)
def promote_model_task(
    validation_results: Dict[str, Any],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Promote validated model to production"""
    logger = get_run_logger()
    
    try:
        if validation_results.get('status') == 'passed':
            registry = ModelRegistryIntegration(config)
            
            promotion_results = registry.promote_candidate(
                candidate_id=validation_results['candidate_id'],
                validation_metrics=validation_results['metrics']
            )
            
            logger.info("Model promotion completed successfully")
            return promotion_results
        else:
            logger.info("Model validation failed, skipping promotion")
            return {'status': 'skipped', 'reason': 'Model validation failed'}
            
    except Exception as e:
        logger.error(f"Model promotion failed: {str(e)}")
        raise

@task(name="collect-performance-metrics", retries=2)
def collect_performance_metrics_task(
    config: Dict[str, Any],
    days: int = 7
) -> Dict[str, Any]:
    """Collect and analyze model performance metrics"""
    logger = get_run_logger()
    
    try:
        from monitoring.metrics_collector import MetricsCollector
        collector = MetricsCollector(config)
        
        metrics = collector.collect_performance_metrics(days=days)
        
        # Check for performance degradation
        if metrics.get('rmse_trend', 0) > 0.1:  # 10% increase in RMSE
            alert_manager = AlertManager(config)
            alert_manager.send_alert(
                severity='medium',
                message=f"Model performance degradation detected. RMSE trend: {metrics['rmse_trend']:.3f}",
                details=metrics
            )
            logger.warning("Performance degradation detected and alert sent")
        
        logger.info("Performance metrics collected successfully")
        return metrics
        
    except Exception as e:
        logger.error(f"Failed to collect performance metrics: {str(e)}")
        raise

@task(name="check-pipeline-health", retries=2)
def check_pipeline_health_task(config: Dict[str, Any]) -> Dict[str, Any]:
    """Check the health of data ingestion pipeline"""
    logger = get_run_logger()
    
    try:
        from monitoring.metrics_collector import MetricsCollector
        collector = MetricsCollector(config)
        
        # Check various health indicators
        data_freshness = collector.check_data_freshness()
        data_quality = collector.check_data_quality()
        prediction_volume = collector.check_prediction_volume()
        
        health_status = {
            'data_freshness': data_freshness,
            'data_quality': data_quality,
            'prediction_volume': prediction_volume,
            'overall_health': 'healthy',
            'timestamp': datetime.now().isoformat()
        }
        
        # Determine overall health
        if (data_freshness.get('status') != 'healthy' or 
            data_quality.get('status') != 'healthy' or
            prediction_volume.get('status') != 'healthy'):
            health_status['overall_health'] = 'unhealthy'
            
            # Send alert
            alert_manager = AlertManager(config)
            alert_manager.send_alert(
                severity='high',
                message="Data pipeline health check failed",
                details=health_status
            )
            logger.warning("Pipeline health check failed and alert sent")
        
        logger.info(f"Pipeline health check completed. Status: {health_status['overall_health']}")
        return health_status
        
    except Exception as e:
        logger.error(f"Pipeline health check failed: {str(e)}")
        raise

# =============================================================================
# FLOWS
# =============================================================================

@flow(
    name="daily-drift-monitoring",
    task_runner=ConcurrentTaskRunner(),
    retries=1,
    retry_delay_seconds=300
)
def daily_drift_monitoring_flow(
    reference_path: str,
    current_data_path: str,
    threshold: float = 0.1,
    webhook_url: Optional[str] = None
) -> Dict[str, Any]:
    """Daily drift detection and monitoring flow"""
    logger = get_run_logger()
    logger.info("Starting daily drift monitoring flow")
    
    # Detect drift
    drift_results = detect_drift_task(
        reference_path=reference_path,
        current_data_path=current_data_path,
        threshold=threshold
    )
    
    # Send alerts if needed
    alert_results = send_drift_alerts_task(
        drift_results=drift_results,
        webhook_url=webhook_url
    )
    
    # Return combined results
    return {
        'drift_results': drift_results,
        'alert_results': alert_results,
        'flow_status': 'completed'
    }

@flow(
    name="weekly-retraining",
    task_runner=ConcurrentTaskRunner(),
    retries=1,
    retry_delay_seconds=600
)
def weekly_retraining_flow(
    config: Dict[str, Any],
    force_retrain: bool = False
) -> Dict[str, Any]:
    """Weekly model retraining and validation flow"""
    logger = get_run_logger()
    logger.info("Starting weekly retraining flow")
    
    # Retrain model
    retrain_results = retrain_model_task(
        config=config,
        force_retrain=force_retrain
    )
    
    # Validate candidate model
    validation_results = validate_candidate_model_task(
        retrain_results=retrain_results,
        config=config
    )
    
    # Promote model if validation passes
    promotion_results = promote_model_task(
        validation_results=validation_results,
        config=config
    )
    
    # Return combined results
    return {
        'retrain_results': retrain_results,
        'validation_results': validation_results,
        'promotion_results': promotion_results,
        'flow_status': 'completed'
    }

@flow(
    name="model-performance-monitoring",
    task_runner=ConcurrentTaskRunner(),
    retries=1
)
def model_performance_monitoring_flow(
    config: Dict[str, Any],
    days: int = 7
) -> Dict[str, Any]:
    """Model performance monitoring flow"""
    logger = get_run_logger()
    logger.info("Starting model performance monitoring flow")
    
    # Collect performance metrics
    metrics = collect_performance_metrics_task(
        config=config,
        days=days
    )
    
    return {
        'metrics': metrics,
        'flow_status': 'completed'
    }

@flow(
    name="pipeline-health-check",
    task_runner=ConcurrentTaskRunner(),
    retries=1
)
def pipeline_health_check_flow(
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Data pipeline health check flow"""
    logger = get_run_logger()
    logger.info("Starting pipeline health check flow")
    
    # Check pipeline health
    health_status = check_pipeline_health_task(config=config)
    
    return {
        'health_status': health_status,
        'flow_status': 'completed'
    }

# =============================================================================
# KUBERNETES-BASED FLOWS
# =============================================================================

@flow(
    name="k8s-retraining",
    task_runner=ConcurrentTaskRunner()
)
def k8s_retraining_flow(
    image: str = "stock-forecasting:latest",
    namespace: str = "mlops",
    config_path: str = "/config/monitoring_config.yaml"
) -> Dict[str, Any]:
    """Kubernetes-based model retraining flow"""
    logger = get_run_logger()
    logger.info("Starting Kubernetes retraining flow")
    
    # Create Kubernetes job
    k8s_job = KubernetesJob(
        name="retrain-model",
        namespace=namespace,
        image=image,
        command=["python", "-m", "monitoring_retraining.retrain.retrain_manager"],
        args=["--config", config_path],
        env_vars={
            "MODEL_PATH": "/models",
            "DATA_PATH": "/data"
        },
        resources={
            "requests": {"memory": "4Gi", "cpu": "2"},
            "limits": {"memory": "8Gi", "cpu": "4"}
        }
    )
    
    # Submit job
    job_result = k8s_job.submit()
    
    logger.info(f"Kubernetes retraining job submitted: {job_result}")
    
    return {
        'job_result': job_result,
        'flow_status': 'completed'
    }

# =============================================================================
# DEPLOYMENTS
# =============================================================================

def create_deployments():
    """Create Prefect deployments for all flows"""
    
    # Daily drift monitoring deployment
    daily_drift_deployment = Deployment.build_from_flow(
        flow=daily_drift_monitoring_flow,
        name="daily-drift-monitoring",
        schedule=CronSchedule(cron="0 9 * * *"),  # 9 AM daily
        parameters={
            "reference_path": "/data/reference",
            "current_data_path": "/data/monitoring",
            "threshold": 0.1
        },
        tags=["monitoring", "drift"]
    )
    
    # Weekly retraining deployment
    weekly_retraining_deployment = Deployment.build_from_flow(
        flow=weekly_retraining_flow,
        name="weekly-retraining",
        schedule=CronSchedule(cron="0 2 * * 1"),  # 2 AM every Monday
        parameters={
            "config": {
                "model_path": "/models",
                "data_path": "/data",
                "reference_data_path": "/data/reference"
            },
            "force_retrain": False
        },
        tags=["retraining", "mlops"]
    )
    
    # Performance monitoring deployment
    performance_deployment = Deployment.build_from_flow(
        flow=model_performance_monitoring_flow,
        name="model-performance-monitoring",
        schedule=CronSchedule(cron="0 10 * * *"),  # 10 AM daily
        parameters={
            "config": {
                "model_path": "/models",
                "data_path": "/data"
            },
            "days": 7
        },
        tags=["monitoring", "performance"]
    )
    
    # Health check deployment
    health_check_deployment = Deployment.build_from_flow(
        flow=pipeline_health_check_flow,
        name="pipeline-health-check",
        schedule=CronSchedule(cron="*/30 * * * *"),  # Every 30 minutes
        parameters={
            "config": {
                "data_path": "/data",
                "model_path": "/models"
            }
        },
        tags=["monitoring", "health", "data"]
    )
    
    # Kubernetes retraining deployment
    k8s_retraining_deployment = Deployment.build_from_flow(
        flow=k8s_retraining_flow,
        name="k8s-retraining",
        schedule=CronSchedule(cron="0 3 * * 1"),  # 3 AM every Monday
        parameters={
            "image": "stock-forecasting:latest",
            "namespace": "mlops",
            "config_path": "/config/monitoring_config.yaml"
        },
        tags=["kubernetes", "retraining"]
    )
    
    return [
        daily_drift_deployment,
        weekly_retraining_deployment,
        performance_deployment,
        health_check_deployment,
        k8s_retraining_deployment
    ]

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def deploy_all_flows():
    """Deploy all monitoring and retraining flows"""
    deployments = create_deployments()
    
    for deployment in deployments:
        deployment.apply()
        print(f"Deployed: {deployment.name}")

def get_flow_status():
    """Get status of all monitoring flows"""
    from prefect.client import get_client
    
    flows = [
        "daily-drift-monitoring",
        "weekly-retraining",
        "model-performance-monitoring", 
        "pipeline-health-check",
        "k8s-retraining"
    ]
    
    status = {}
    with get_client() as client:
        for flow_name in flows:
            try:
                flow_runs = client.read_flow_runs(
                    flow_filter={"name": {"any_": [flow_name]}},
                    limit=1,
                    sort="START_TIME_DESC"
                )
                
                if flow_runs:
                    latest_run = flow_runs[0]
                    status[flow_name] = {
                        'last_run': latest_run.start_time,
                        'status': latest_run.state.type.value,
                        'flow_run_id': latest_run.id
                    }
                else:
                    status[flow_name] = {
                        'last_run': None,
                        'status': 'never_run',
                        'flow_run_id': None
                    }
            except Exception as e:
                status[flow_name] = {
                    'last_run': None,
                    'status': f'error: {str(e)}',
                    'flow_run_id': None
                }
    
    return status

if __name__ == "__main__":
    # Deploy all flows
    print("Deploying Prefect flows...")
    deploy_all_flows()
    
    # Check flow status
    print("\nFlow Status:")
    status = get_flow_status()
    for flow_name, info in status.items():
        print(f"{flow_name}: {info['status']} (last run: {info['last_run']})")
