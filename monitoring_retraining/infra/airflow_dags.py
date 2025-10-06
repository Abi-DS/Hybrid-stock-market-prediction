"""
Airflow DAGs for Stock Market Monitoring & Retraining Pipeline

This module contains Airflow DAGs for:
1. Daily drift monitoring
2. Weekly retraining jobs
3. Model validation and promotion
4. Alert management

Requirements:
- apache-airflow>=2.5.0
- airflow-providers-postgres>=5.0.0
- airflow-providers-kubernetes>=4.0.0
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator
from airflow.operators.kubernetes_pod import KubernetesPodOperator
from airflow.models import Variable
from airflow.utils.dates import days_ago
import os
import sys

# Add monitoring_retraining to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from monitoring.drift_detector import DriftDetector
from monitoring.alert_manager import AlertManager
from retrain.retrain_manager import RetrainManager
from registry.model_registry_integration import ModelRegistryIntegration

# Default arguments for all DAGs
default_args = {
    'owner': 'mlops-team',
    'depends_on_past': False,
    'start_date': days_ago(1),
    'email_on_failure': True,
    'email_on_retry': False,
    'retries': 2,
    'retry_delay': timedelta(minutes=5),
    'email': ['mlops-alerts@company.com']
}

# Configuration from Airflow Variables
MONITORING_CONFIG = {
    'data_path': Variable.get("monitoring_data_path", "/data/monitoring"),
    'model_path': Variable.get("model_path", "/models"),
    'reference_data_path': Variable.get("reference_data_path", "/data/reference"),
    'alert_webhook': Variable.get("slack_webhook_url", ""),
    'drift_threshold': float(Variable.get("drift_threshold", "0.1")),
    'retrain_threshold': float(Variable.get("retrain_threshold", "0.15")),
    'validation_threshold': float(Variable.get("validation_threshold", "0.05"))
}

# =============================================================================
# DAILY DRIFT MONITORING DAG
# =============================================================================

def run_drift_detection(**context):
    """Run drift detection and trigger alerts if needed"""
    detector = DriftDetector(MONITORING_CONFIG)
    
    # Run drift detection
    drift_results = detector.detect_drift(
        reference_path=MONITORING_CONFIG['reference_data_path'],
        current_data_path=MONITORING_CONFIG['data_path'],
        threshold=MONITORING_CONFIG['drift_threshold']
    )
    
    # Check if retraining is needed
    if drift_results['needs_retraining']:
        # Trigger retraining DAG
        from airflow.api.client.local_client import Client
        client = Client(None, None)
        client.trigger_dag(dag_id='weekly_retraining', conf={'force_retrain': True})
    
    return drift_results

def send_drift_alerts(**context):
    """Send alerts based on drift detection results"""
    drift_results = context['task_instance'].xcom_pull(task_ids='drift_detection')
    
    if drift_results['needs_retraining']:
        alert_manager = AlertManager(MONITORING_CONFIG)
        alert_manager.send_alert(
            severity='high',
            message=f"Data drift detected. PSI: {drift_results['psi_score']:.3f}",
            details=drift_results
        )

# Daily drift monitoring DAG
drift_monitoring_dag = DAG(
    'daily_drift_monitoring',
    default_args=default_args,
    description='Daily drift detection and monitoring',
    schedule_interval='0 9 * * *',  # Run at 9 AM daily
    catchup=False,
    max_active_runs=1,
    tags=['monitoring', 'drift']
)

drift_detection_task = PythonOperator(
    task_id='drift_detection',
    python_callable=run_drift_detection,
    dag=drift_monitoring_dag
)

drift_alerts_task = PythonOperator(
    task_id='send_drift_alerts',
    python_callable=send_drift_alerts,
    dag=drift_monitoring_dag
)

drift_detection_task >> drift_alerts_task

# =============================================================================
# WEEKLY RETRAINING DAG
# =============================================================================

def run_retraining(**context):
    """Execute retraining pipeline"""
    retrain_manager = RetrainManager(MONITORING_CONFIG)
    
    # Check if retraining is needed
    force_retrain = context.get('dag_run').conf.get('force_retrain', False)
    
    if force_retrain or retrain_manager.should_retrain():
        # Execute retraining
        retrain_results = retrain_manager.execute_retraining()
        return retrain_results
    else:
        return {'status': 'skipped', 'reason': 'No retraining needed'}

def validate_candidate_model(**context):
    """Validate the newly trained candidate model"""
    retrain_results = context['task_instance'].xcom_pull(task_ids='retrain_model')
    
    if retrain_results['status'] == 'success':
        from retrain.validation_suite import ValidationSuite
        validator = ValidationSuite(MONITORING_CONFIG)
        
        validation_results = validator.validate_candidate(
            model_path=retrain_results['model_path'],
            test_data_path=retrain_results['test_data_path']
        )
        
        return validation_results
    else:
        return {'status': 'skipped', 'reason': 'No candidate model to validate'}

def promote_model(**context):
    """Promote validated model to production"""
    validation_results = context['task_instance'].xcom_pull(task_ids='validate_model')
    
    if validation_results['status'] == 'passed':
        registry = ModelRegistryIntegration(MONITORING_CONFIG)
        
        promotion_results = registry.promote_candidate(
            candidate_id=validation_results['candidate_id'],
            validation_metrics=validation_results['metrics']
        )
        
        return promotion_results
    else:
        return {'status': 'skipped', 'reason': 'Model validation failed'}

# Weekly retraining DAG
retraining_dag = DAG(
    'weekly_retraining',
    default_args=default_args,
    description='Weekly model retraining and validation',
    schedule_interval='0 2 * * 1',  # Run at 2 AM every Monday
    catchup=False,
    max_active_runs=1,
    tags=['retraining', 'mlops']
)

retrain_task = PythonOperator(
    task_id='retrain_model',
    python_callable=run_retraining,
    dag=retraining_dag
)

validate_task = PythonOperator(
    task_id='validate_model',
    python_callable=validate_candidate_model,
    dag=retraining_dag
)

promote_task = PythonOperator(
    task_id='promote_model',
    python_callable=promote_model,
    dag=retraining_dag
)

retrain_task >> validate_task >> promote_task

# =============================================================================
# KUBERNETES-BASED RETRAINING DAG
# =============================================================================

# Kubernetes retraining job
k8s_retraining_dag = DAG(
    'k8s_retraining',
    default_args=default_args,
    description='Kubernetes-based model retraining',
    schedule_interval='0 3 * * 1',  # Run at 3 AM every Monday
    catchup=False,
    max_active_runs=1,
    tags=['kubernetes', 'retraining']
)

k8s_retrain_task = KubernetesPodOperator(
    task_id='k8s_retrain_model',
    name='retrain-model',
    namespace='mlops',
    image='stock-forecasting:latest',
    cmds=['python', '-m', 'monitoring_retraining.retrain.retrain_manager'],
    arguments=['--config', '/config/monitoring_config.yaml'],
    env_vars={
        'MODEL_PATH': MONITORING_CONFIG['model_path'],
        'DATA_PATH': MONITORING_CONFIG['data_path']
    },
    volumes=[
        {
            'name': 'model-storage',
            'persistentVolumeClaim': {'claimName': 'model-pvc'}
        },
        {
            'name': 'data-storage', 
            'persistentVolumeClaim': {'claimName': 'data-pvc'}
        }
    ],
    volume_mounts=[
        {'name': 'model-storage', 'mountPath': '/models'},
        {'name': 'data-storage', 'mountPath': '/data'}
    ],
    resources={'request_memory': '4Gi', 'request_cpu': '2'},
    get_logs=True,
    dag=k8s_retraining_dag
)

# =============================================================================
# MODEL PERFORMANCE MONITORING DAG
# =============================================================================

def collect_performance_metrics(**context):
    """Collect and analyze model performance metrics"""
    from monitoring.metrics_collector import MetricsCollector
    
    collector = MetricsCollector(MONITORING_CONFIG)
    
    # Collect metrics for the last 7 days
    metrics = collector.collect_performance_metrics(days=7)
    
    # Check for performance degradation
    if metrics['rmse_trend'] > 0.1:  # 10% increase in RMSE
        alert_manager = AlertManager(MONITORING_CONFIG)
        alert_manager.send_alert(
            severity='medium',
            message=f"Model performance degradation detected. RMSE trend: {metrics['rmse_trend']:.3f}",
            details=metrics
        )
    
    return metrics

# Performance monitoring DAG
performance_dag = DAG(
    'model_performance_monitoring',
    default_args=default_args,
    description='Monitor model performance and detect degradation',
    schedule_interval='0 10 * * *',  # Run at 10 AM daily
    catchup=False,
    max_active_runs=1,
    tags=['monitoring', 'performance']
)

performance_task = PythonOperator(
    task_id='collect_performance_metrics',
    python_callable=collect_performance_metrics,
    dag=performance_dag
)

# =============================================================================
# DATA PIPELINE HEALTH CHECK DAG
# =============================================================================

def check_data_pipeline_health(**context):
    """Check the health of data ingestion pipeline"""
    from monitoring.metrics_collector import MetricsCollector
    
    collector = MetricsCollector(MONITORING_CONFIG)
    
    # Check data freshness
    data_freshness = collector.check_data_freshness()
    
    # Check data quality
    data_quality = collector.check_data_quality()
    
    # Check prediction volume
    prediction_volume = collector.check_prediction_volume()
    
    health_status = {
        'data_freshness': data_freshness,
        'data_quality': data_quality,
        'prediction_volume': prediction_volume,
        'overall_health': 'healthy'
    }
    
    # Determine overall health
    if (data_freshness['status'] != 'healthy' or 
        data_quality['status'] != 'healthy' or
        prediction_volume['status'] != 'healthy'):
        health_status['overall_health'] = 'unhealthy'
        
        # Send alert
        alert_manager = AlertManager(MONITORING_CONFIG)
        alert_manager.send_alert(
            severity='high',
            message="Data pipeline health check failed",
            details=health_status
        )
    
    return health_status

# Data pipeline health check DAG
health_check_dag = DAG(
    'data_pipeline_health_check',
    default_args=default_args,
    description='Check data pipeline health and data quality',
    schedule_interval='*/30 * * * *',  # Run every 30 minutes
    catchup=False,
    max_active_runs=1,
    tags=['monitoring', 'health', 'data']
)

health_check_task = PythonOperator(
    task_id='check_pipeline_health',
    python_callable=check_data_pipeline_health,
    dag=health_check_dag
)

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def get_dag_status():
    """Get status of all monitoring DAGs"""
    from airflow.models import DagRun
    
    dags = [
        'daily_drift_monitoring',
        'weekly_retraining', 
        'k8s_retraining',
        'model_performance_monitoring',
        'data_pipeline_health_check'
    ]
    
    status = {}
    for dag_id in dags:
        latest_run = DagRun.find(dag_id=dag_id, state='success').first()
        if latest_run:
            status[dag_id] = {
                'last_success': latest_run.end_date,
                'status': 'healthy'
            }
        else:
            status[dag_id] = {
                'last_success': None,
                'status': 'unknown'
            }
    
    return status

if __name__ == "__main__":
    # Test DAG status
    print("Monitoring DAGs Status:")
    status = get_dag_status()
    for dag_id, info in status.items():
        print(f"{dag_id}: {info['status']} (last success: {info['last_success']})")
