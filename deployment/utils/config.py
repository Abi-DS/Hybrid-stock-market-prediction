"""
Configuration Management for Stock Market Forecasting API

This module provides configuration loading and management capabilities
for the stock market forecasting service.
"""

import yaml
import json
import os
from typing import Dict, Any, Optional, Union
from pathlib import Path
from dataclasses import dataclass, asdict
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class APIConfig:
    """API configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    reload: bool = False
    log_level: str = "info"
    cors_origins: list = None
    trusted_hosts: list = None
    
    def __post_init__(self):
        if self.cors_origins is None:
            self.cors_origins = ["*"]
        if self.trusted_hosts is None:
            self.trusted_hosts = ["*"]


@dataclass
class ModelConfig:
    """Model configuration."""
    auto_load: bool = True
    max_models: int = 10
    model_cache_size: int = 5
    device: str = "cpu"
    batch_size: int = 32
    timeout_seconds: int = 30


@dataclass
class EnsembleConfig:
    """Ensemble configuration."""
    method: str = "simple_avg"  # 'simple_avg', 'weighted_avg', 'stacking'
    weights: Dict[str, float] = None
    meta_learner_path: Optional[str] = None
    fallback_method: str = "simple_avg"
    
    def __post_init__(self):
        if self.weights is None:
            self.weights = {}


@dataclass
class PreprocessingConfig:
    """Preprocessing configuration."""
    scaler_type: str = "standard"  # 'standard', 'minmax', 'robust'
    handle_missing: str = "mean"  # 'mean', 'median', 'mode', 'drop'
    window_size: int = 30
    normalize_features: bool = True
    remove_outliers: bool = False
    outlier_threshold: float = 3.0


@dataclass
class RegistryConfig:
    """Model registry configuration."""
    db_path: str = "models/registry.db"
    models_dir: str = "models"
    staging_dir: str = "models/staging"
    production_dir: str = "models/production"


@dataclass
class MetricsConfig:
    """Metrics configuration."""
    enabled: bool = True
    max_history_size: int = 10000
    collection_interval: int = 30
    prometheus_port: int = 9090


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "json"
    file_path: Optional[str] = None
    console_output: bool = True
    service_name: str = "stock-forecasting-api"


@dataclass
class SecurityConfig:
    """Security configuration."""
    api_key_enabled: bool = False
    api_key_header: str = "X-API-Key"
    allowed_api_keys: list = None
    rate_limit_enabled: bool = False
    rate_limit_requests: int = 100
    rate_limit_window: int = 60  # seconds
    
    def __post_init__(self):
        if self.allowed_api_keys is None:
            self.allowed_api_keys = []


@dataclass
class MonitoringConfig:
    """Monitoring configuration."""
    health_check_interval: int = 30
    readiness_check_interval: int = 10
    metrics_endpoint: str = "/metrics"
    health_endpoint: str = "/health"
    ready_endpoint: str = "/ready"


@dataclass
class DeploymentConfig:
    """Deployment configuration."""
    environment: str = "development"  # 'development', 'staging', 'production'
    debug: bool = False
    ssl_enabled: bool = False
    ssl_cert_path: Optional[str] = None
    ssl_key_path: Optional[str] = None


class ConfigManager:
    """Configuration manager for the forecasting API."""
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize configuration manager."""
        self.config_path = config_path
        self.config: Dict[str, Any] = {}
        self._loaded = False
    
    def load_config(self, config_path: Optional[str] = None) -> Dict[str, Any]:
        """Load configuration from file and environment variables."""
        if config_path:
            self.config_path = config_path
        
        # Load from file if path is provided
        if self.config_path:
            self._load_from_file()
        
        # Load from environment variables
        self._load_from_env()
        
        # Set defaults
        self._set_defaults()
        
        self._loaded = True
        logger.info("Configuration loaded successfully")
        
        return self.config
    
    def _load_from_file(self):
        """Load configuration from file."""
        if not self.config_path:
            return
        
        config_file = Path(self.config_path)
        
        if not config_file.exists():
            logger.warning(f"Configuration file not found: {self.config_path}")
            return
        
        try:
            if config_file.suffix in ['.yaml', '.yml']:
                with open(config_file, 'r') as f:
                    file_config = yaml.safe_load(f)
            elif config_file.suffix == '.json':
                with open(config_file, 'r') as f:
                    file_config = json.load(f)
            else:
                logger.warning(f"Unsupported configuration file format: {config_file.suffix}")
                return
            
            # Merge with existing config
            self._merge_config(file_config)
            logger.info(f"Configuration loaded from file: {self.config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration from file: {e}")
    
    def _load_from_env(self):
        """Load configuration from environment variables."""
        env_config = {}
        
        # API configuration
        if os.getenv('API_HOST'):
            env_config.setdefault('api', {})['host'] = os.getenv('API_HOST')
        if os.getenv('API_PORT'):
            env_config.setdefault('api', {})['port'] = int(os.getenv('API_PORT'))
        if os.getenv('API_WORKERS'):
            env_config.setdefault('api', {})['workers'] = int(os.getenv('API_WORKERS'))
        if os.getenv('API_LOG_LEVEL'):
            env_config.setdefault('api', {})['log_level'] = os.getenv('API_LOG_LEVEL')
        
        # Model configuration
        if os.getenv('MODEL_DEVICE'):
            env_config.setdefault('models', {})['device'] = os.getenv('MODEL_DEVICE')
        if os.getenv('MODEL_AUTO_LOAD'):
            env_config.setdefault('models', {})['auto_load'] = os.getenv('MODEL_AUTO_LOAD').lower() == 'true'
        if os.getenv('MODEL_MAX_MODELS'):
            env_config.setdefault('models', {})['max_models'] = int(os.getenv('MODEL_MAX_MODELS'))
        
        # Ensemble configuration
        if os.getenv('ENSEMBLE_METHOD'):
            env_config.setdefault('ensemble', {})['method'] = os.getenv('ENSEMBLE_METHOD')
        
        # Registry configuration
        if os.getenv('REGISTRY_DB_PATH'):
            env_config.setdefault('registry', {})['db_path'] = os.getenv('REGISTRY_DB_PATH')
        if os.getenv('MODELS_DIR'):
            env_config.setdefault('registry', {})['models_dir'] = os.getenv('MODELS_DIR')
        
        # Security configuration
        if os.getenv('API_KEY_ENABLED'):
            env_config.setdefault('security', {})['api_key_enabled'] = os.getenv('API_KEY_ENABLED').lower() == 'true'
        if os.getenv('ALLOWED_API_KEYS'):
            keys = os.getenv('ALLOWED_API_KEYS').split(',')
            env_config.setdefault('security', {})['allowed_api_keys'] = [key.strip() for key in keys]
        
        # Deployment configuration
        if os.getenv('ENVIRONMENT'):
            env_config.setdefault('deployment', {})['environment'] = os.getenv('ENVIRONMENT')
        if os.getenv('DEBUG'):
            env_config.setdefault('deployment', {})['debug'] = os.getenv('DEBUG').lower() == 'true'
        
        # Merge environment config
        self._merge_config(env_config)
        logger.info("Configuration loaded from environment variables")
    
    def _merge_config(self, new_config: Dict[str, Any]):
        """Merge new configuration with existing config."""
        for key, value in new_config.items():
            if key in self.config and isinstance(self.config[key], dict) and isinstance(value, dict):
                self.config[key].update(value)
            else:
                self.config[key] = value
    
    def _set_defaults(self):
        """Set default configuration values."""
        defaults = {
            'api': asdict(APIConfig()),
            'models': asdict(ModelConfig()),
            'ensemble': asdict(EnsembleConfig()),
            'preprocessing': asdict(PreprocessingConfig()),
            'registry': asdict(RegistryConfig()),
            'metrics': asdict(MetricsConfig()),
            'logging': asdict(LoggingConfig()),
            'security': asdict(SecurityConfig()),
            'monitoring': asdict(MonitoringConfig()),
            'deployment': asdict(DeploymentConfig())
        }
        
        for section, default_values in defaults.items():
            if section not in self.config:
                self.config[section] = default_values
            else:
                # Merge with existing values
                for key, value in default_values.items():
                    if key not in self.config[section]:
                        self.config[section][key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key (supports dot notation)."""
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any):
        """Set configuration value by key (supports dot notation)."""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """Get entire configuration section."""
        return self.config.get(section, {})
    
    def save_config(self, path: str, format: str = 'yaml'):
        """Save current configuration to file."""
        try:
            config_file = Path(path)
            config_file.parent.mkdir(parents=True, exist_ok=True)
            
            if format.lower() == 'yaml':
                with open(config_file, 'w') as f:
                    yaml.dump(self.config, f, default_flow_style=False, indent=2)
            elif format.lower() == 'json':
                with open(config_file, 'w') as f:
                    json.dump(self.config, f, indent=2)
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            logger.info(f"Configuration saved to {path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise
    
    def validate_config(self) -> bool:
        """Validate configuration values."""
        try:
            # Validate API configuration
            api_config = self.get_section('api')
            if not isinstance(api_config.get('port'), int) or api_config.get('port') <= 0:
                raise ValueError("Invalid API port")
            
            # Validate model configuration
            model_config = self.get_section('models')
            if not isinstance(model_config.get('max_models'), int) or model_config.get('max_models') <= 0:
                raise ValueError("Invalid max_models value")
            
            # Validate ensemble configuration
            ensemble_config = self.get_section('ensemble')
            valid_methods = ['simple_avg', 'weighted_avg', 'stacking']
            if ensemble_config.get('method') not in valid_methods:
                raise ValueError(f"Invalid ensemble method: {ensemble_config.get('method')}")
            
            # Validate security configuration
            security_config = self.get_section('security')
            if security_config.get('api_key_enabled') and not security_config.get('allowed_api_keys'):
                raise ValueError("API key enabled but no allowed keys configured")
            
            logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Configuration validation failed: {e}")
            return False
    
    def get_environment_config(self) -> Dict[str, Any]:
        """Get environment-specific configuration."""
        environment = self.get('deployment.environment', 'development')
        
        env_configs = {
            'development': {
                'api': {'debug': True, 'reload': True},
                'logging': {'level': 'DEBUG'},
                'security': {'api_key_enabled': False}
            },
            'staging': {
                'api': {'debug': False, 'reload': False},
                'logging': {'level': 'INFO'},
                'security': {'api_key_enabled': True}
            },
            'production': {
                'api': {'debug': False, 'reload': False},
                'logging': {'level': 'WARNING'},
                'security': {'api_key_enabled': True},
                'metrics': {'enabled': True}
            }
        }
        
        return env_configs.get(environment, {})


# Global configuration instance
_config_manager: Optional[ConfigManager] = None


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load configuration using global config manager."""
    global _config_manager
    
    if _config_manager is None:
        _config_manager = ConfigManager(config_path)
    
    return _config_manager.load_config(config_path)


def get_config(key: str, default: Any = None) -> Any:
    """Get configuration value using global config manager."""
    global _config_manager
    
    if _config_manager is None:
        _config_manager = ConfigManager()
        _config_manager.load_config()
    
    return _config_manager.get(key, default)


def set_config(key: str, value: Any):
    """Set configuration value using global config manager."""
    global _config_manager
    
    if _config_manager is None:
        _config_manager = ConfigManager()
        _config_manager.load_config()
    
    _config_manager.set(key, value)


# Example configuration files
def create_example_config():
    """Create example configuration files."""
    
    # API configuration
    api_config = {
        'api': {
            'host': '0.0.0.0',
            'port': 8000,
            'workers': 4,
            'reload': False,
            'log_level': 'info',
            'cors_origins': ['*'],
            'trusted_hosts': ['*']
        },
        'models': {
            'auto_load': True,
            'max_models': 10,
            'model_cache_size': 5,
            'device': 'cpu',
            'batch_size': 32,
            'timeout_seconds': 30
        },
        'ensemble': {
            'method': 'weighted_avg',
            'weights': {
                'lstm': 0.3,
                'transformer': 0.4,
                'cnn_lstm': 0.2,
                'lightweight_transformer': 0.1
            },
            'fallback_method': 'simple_avg'
        },
        'preprocessing': {
            'scaler_type': 'standard',
            'handle_missing': 'mean',
            'window_size': 30,
            'normalize_features': True,
            'remove_outliers': False,
            'outlier_threshold': 3.0
        },
        'registry': {
            'db_path': 'models/registry.db',
            'models_dir': 'models',
            'staging_dir': 'models/staging',
            'production_dir': 'models/production'
        },
        'metrics': {
            'enabled': True,
            'max_history_size': 10000,
            'collection_interval': 30,
            'prometheus_port': 9090
        },
        'logging': {
            'level': 'INFO',
            'format': 'json',
            'file_path': 'logs/api.log',
            'console_output': True,
            'service_name': 'stock-forecasting-api'
        },
        'security': {
            'api_key_enabled': False,
            'api_key_header': 'X-API-Key',
            'allowed_api_keys': [],
            'rate_limit_enabled': False,
            'rate_limit_requests': 100,
            'rate_limit_window': 60
        },
        'monitoring': {
            'health_check_interval': 30,
            'readiness_check_interval': 10,
            'metrics_endpoint': '/metrics',
            'health_endpoint': '/health',
            'ready_endpoint': '/ready'
        },
        'deployment': {
            'environment': 'development',
            'debug': False,
            'ssl_enabled': False
        }
    }
    
    # Save example configurations
    config_manager = ConfigManager()
    config_manager.config = api_config
    
    # Save YAML version
    config_manager.save_config('config/api_config.yaml', 'yaml')
    
    # Save JSON version
    config_manager.save_config('config/api_config.json', 'json')
    
    print("Example configuration files created:")
    print("- config/api_config.yaml")
    print("- config/api_config.json")


# Example usage
if __name__ == "__main__":
    # Create example config
    create_example_config()
    
    # Test configuration loading
    config = load_config('config/api_config.yaml')
    print(f"Loaded configuration: {config['api']['host']}:{config['api']['port']}")
    
    # Test configuration access
    port = get_config('api.port')
    print(f"API port: {port}")
    
    # Test configuration setting
    set_config('api.port', 9000)
    new_port = get_config('api.port')
    print(f"New API port: {new_port}")
