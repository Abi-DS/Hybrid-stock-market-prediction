"""
Model Registry Integration for Stock Market Forecasting

This module provides integration with the model registry for managing
model versions, metadata, and deployment configurations.
"""

import asyncio
import logging
import json
import sqlite3
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, asdict
import hashlib
import shutil
import aiofiles
import aiofiles.os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ModelMetadata:
    """Model metadata container."""
    name: str
    version: str
    type: str
    path: str
    input_shape: List[int]
    output_shape: List[int]
    metrics: Dict[str, float]
    created_at: str
    updated_at: str
    status: str  # 'staging', 'production', 'archived'
    tags: List[str]
    description: str
    author: str
    model_size_mb: float
    checksum: str
    dependencies: Dict[str, str]
    preprocessing_config: Dict[str, Any]
    postprocessing_config: Dict[str, Any]
    deployment_config: Dict[str, Any]


@dataclass
class DeploymentConfig:
    """Deployment configuration."""
    model_name: str
    version: str
    environment: str  # 'staging', 'production'
    replicas: int
    resources: Dict[str, Any]
    health_check: Dict[str, Any]
    scaling: Dict[str, Any]
    monitoring: Dict[str, Any]


class ModelRegistry:
    """Model registry for managing model versions and deployments."""
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize model registry."""
        self.config = config
        self.db_path = config.get('db_path', 'models/registry.db')
        self.models_dir = Path(config.get('models_dir', 'models'))
        self.staging_dir = Path(config.get('staging_dir', 'models/staging'))
        self.production_dir = Path(config.get('production_dir', 'models/production'))
        
        # Create directories
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.production_dir.mkdir(parents=True, exist_ok=True)
        
        self._initialized = False
        
    async def initialize(self):
        """Initialize the model registry."""
        if self._initialized:
            return
        
        logger.info("Initializing model registry...")
        
        try:
            # Initialize database
            await self._init_database()
            
            # Load existing models
            await self._load_existing_models()
            
            self._initialized = True
            logger.info("Model registry initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize model registry: {e}")
            raise
    
    async def _init_database(self):
        """Initialize the SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create models table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                type TEXT NOT NULL,
                path TEXT NOT NULL,
                input_shape TEXT NOT NULL,
                output_shape TEXT NOT NULL,
                metrics TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                tags TEXT NOT NULL,
                description TEXT,
                author TEXT,
                model_size_mb REAL,
                checksum TEXT,
                dependencies TEXT,
                preprocessing_config TEXT,
                postprocessing_config TEXT,
                deployment_config TEXT,
                UNIQUE(name, version)
            )
        ''')
        
        # Create deployments table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS deployments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                version TEXT NOT NULL,
                environment TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                config TEXT NOT NULL,
                UNIQUE(model_name, environment)
            )
        ''')
        
        # Create model history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS model_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_name TEXT NOT NULL,
                version TEXT NOT NULL,
                action TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                details TEXT
            )
        ''')
        
        conn.commit()
        conn.close()
        
        logger.info("Database initialized successfully")
    
    async def _load_existing_models(self):
        """Load existing models from the filesystem."""
        # This would scan the models directory and register any existing models
        # For now, we'll just log that we're ready
        logger.info("Ready to load existing models")
    
    async def register_model(
        self,
        name: str,
        version: str,
        model_type: str,
        path: str,
        metrics: Dict[str, float] = None,
        tags: List[str] = None,
        description: str = "",
        author: str = "",
        dependencies: Dict[str, str] = None,
        preprocessing_config: Dict[str, Any] = None,
        postprocessing_config: Dict[str, Any] = None,
        deployment_config: Dict[str, Any] = None
    ) -> str:
        """Register a new model version."""
        try:
            logger.info(f"Registering model {name} version {version}")
            
            # Validate model file exists
            model_path = Path(path)
            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {path}")
            
            # Calculate model metadata
            model_size_mb = model_path.stat().st_size / (1024 * 1024)
            checksum = await self._calculate_checksum(model_path)
            
            # Create model metadata
            metadata = ModelMetadata(
                name=name,
                version=version,
                type=model_type,
                path=str(model_path.absolute()),
                input_shape=[],  # Will be updated when model is loaded
                output_shape=[],  # Will be updated when model is loaded
                metrics=metrics or {},
                created_at=datetime.now().isoformat(),
                updated_at=datetime.now().isoformat(),
                status='staging',
                tags=tags or [],
                description=description,
                author=author,
                model_size_mb=model_size_mb,
                checksum=checksum,
                dependencies=dependencies or {},
                preprocessing_config=preprocessing_config or {},
                postprocessing_config=postprocessing_config or {},
                deployment_config=deployment_config or {}
            )
            
            # Copy model to staging directory
            staging_path = self.staging_dir / f"{name}_{version}"
            staging_path.mkdir(exist_ok=True)
            
            model_dest = staging_path / "model.pkl"
            shutil.copy2(model_path, model_dest)
            
            # Update metadata with new path
            metadata.path = str(model_dest.absolute())
            
            # Save to database
            await self._save_model_metadata(metadata)
            
            # Log registration
            await self._log_model_action(name, version, "registered", f"Model registered with size {model_size_mb:.2f} MB")
            
            logger.info(f"Model {name} v{version} registered successfully")
            return f"{name}_{version}"
            
        except Exception as e:
            logger.error(f"Failed to register model {name} v{version}: {e}")
            raise
    
    async def _calculate_checksum(self, file_path: Path) -> str:
        """Calculate SHA256 checksum of a file."""
        sha256_hash = hashlib.sha256()
        
        async with aiofiles.open(file_path, 'rb') as f:
            while chunk := await f.read(8192):
                sha256_hash.update(chunk)
        
        return sha256_hash.hexdigest()
    
    async def _save_model_metadata(self, metadata: ModelMetadata):
        """Save model metadata to database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT OR REPLACE INTO models (
                name, version, type, path, input_shape, output_shape,
                metrics, created_at, updated_at, status, tags, description,
                author, model_size_mb, checksum, dependencies,
                preprocessing_config, postprocessing_config, deployment_config
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            metadata.name, metadata.version, metadata.type, metadata.path,
            json.dumps(metadata.input_shape), json.dumps(metadata.output_shape),
            json.dumps(metadata.metrics), metadata.created_at, metadata.updated_at,
            metadata.status, json.dumps(metadata.tags), metadata.description,
            metadata.author, metadata.model_size_mb, metadata.checksum,
            json.dumps(metadata.dependencies), json.dumps(metadata.preprocessing_config),
            json.dumps(metadata.postprocessing_config), json.dumps(metadata.deployment_config)
        ))
        
        conn.commit()
        conn.close()
    
    async def list_models(
        self,
        status: str = None,
        model_type: str = None,
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """List models in the registry."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        query = "SELECT * FROM models WHERE 1=1"
        params = []
        
        if status:
            query += " AND status = ?"
            params.append(status)
        
        if model_type:
            query += " AND type = ?"
            params.append(model_type)
        
        query += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        
        cursor.execute(query, params)
        rows = cursor.fetchall()
        
        # Get column names
        columns = [description[0] for description in cursor.description]
        
        # Convert to list of dictionaries
        models = []
        for row in rows:
            model_dict = dict(zip(columns, row))
            
            # Parse JSON fields
            model_dict['input_shape'] = json.loads(model_dict['input_shape'])
            model_dict['output_shape'] = json.loads(model_dict['output_shape'])
            model_dict['metrics'] = json.loads(model_dict['metrics'])
            model_dict['tags'] = json.loads(model_dict['tags'])
            model_dict['dependencies'] = json.loads(model_dict['dependencies'])
            model_dict['preprocessing_config'] = json.loads(model_dict['preprocessing_config'])
            model_dict['postprocessing_config'] = json.loads(model_dict['postprocessing_config'])
            model_dict['deployment_config'] = json.loads(model_dict['deployment_config'])
            
            models.append(model_dict)
        
        conn.close()
        return models
    
    async def get_model(self, name: str, version: str = None) -> Optional[Dict[str, Any]]:
        """Get a specific model."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if version:
            cursor.execute("SELECT * FROM models WHERE name = ? AND version = ?", (name, version))
        else:
            cursor.execute("SELECT * FROM models WHERE name = ? ORDER BY updated_at DESC LIMIT 1", (name,))
        
        row = cursor.fetchone()
        
        if not row:
            conn.close()
            return None
        
        # Get column names
        columns = [description[0] for description in cursor.description]
        model_dict = dict(zip(columns, row))
        
        # Parse JSON fields
        model_dict['input_shape'] = json.loads(model_dict['input_shape'])
        model_dict['output_shape'] = json.loads(model_dict['output_shape'])
        model_dict['metrics'] = json.loads(model_dict['metrics'])
        model_dict['tags'] = json.loads(model_dict['tags'])
        model_dict['dependencies'] = json.loads(model_dict['dependencies'])
        model_dict['preprocessing_config'] = json.loads(model_dict['preprocessing_config'])
        model_dict['postprocessing_config'] = json.loads(model_dict['postprocessing_config'])
        model_dict['deployment_config'] = json.loads(model_dict['deployment_config'])
        
        conn.close()
        return model_dict
    
    async def promote_model(self, name: str, version: str, environment: str = 'production') -> bool:
        """Promote a model to production."""
        try:
            logger.info(f"Promoting model {name} v{version} to {environment}")
            
            # Get model metadata
            model = await self.get_model(name, version)
            if not model:
                raise ValueError(f"Model {name} v{version} not found")
            
            # Copy model to production directory
            if environment == 'production':
                prod_path = self.production_dir / f"{name}_{version}"
                prod_path.mkdir(exist_ok=True)
                
                model_dest = prod_path / "model.pkl"
                shutil.copy2(model['path'], model_dest)
                
                # Update model status
                await self._update_model_status(name, version, 'production')
                
                # Create deployment record
                await self._create_deployment(name, version, environment)
                
                # Log promotion
                await self._log_model_action(name, version, "promoted", f"Promoted to {environment}")
                
                logger.info(f"Model {name} v{version} promoted to {environment} successfully")
                return True
            
        except Exception as e:
            logger.error(f"Failed to promote model {name} v{version}: {e}")
            return False
    
    async def _update_model_status(self, name: str, version: str, status: str):
        """Update model status in database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "UPDATE models SET status = ?, updated_at = ? WHERE name = ? AND version = ?",
            (status, datetime.now().isoformat(), name, version)
        )
        
        conn.commit()
        conn.close()
    
    async def _create_deployment(self, name: str, version: str, environment: str):
        """Create deployment record."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get model deployment config
        model = await self.get_model(name, version)
        deployment_config = model.get('deployment_config', {})
        
        cursor.execute('''
            INSERT OR REPLACE INTO deployments (
                model_name, version, environment, status, created_at, updated_at, config
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (
            name, version, environment, 'active',
            datetime.now().isoformat(), datetime.now().isoformat(),
            json.dumps(deployment_config)
        ))
        
        conn.commit()
        conn.close()
    
    async def _log_model_action(self, name: str, version: str, action: str, details: str = ""):
        """Log model action to history."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO model_history (model_name, version, action, timestamp, details)
            VALUES (?, ?, ?, ?, ?)
        ''', (name, version, action, datetime.now().isoformat(), details))
        
        conn.commit()
        conn.close()
    
    async def get_deployments(self, environment: str = None) -> List[Dict[str, Any]]:
        """Get deployment information."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if environment:
            cursor.execute("SELECT * FROM deployments WHERE environment = ?", (environment,))
        else:
            cursor.execute("SELECT * FROM deployments")
        
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
        
        deployments = []
        for row in rows:
            deployment_dict = dict(zip(columns, row))
            deployment_dict['config'] = json.loads(deployment_dict['config'])
            deployments.append(deployment_dict)
        
        conn.close()
        return deployments
    
    async def get_model_history(self, name: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Get model history."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute(
            "SELECT * FROM model_history WHERE model_name = ? ORDER BY timestamp DESC LIMIT ?",
            (name, limit)
        )
        
        rows = cursor.fetchall()
        columns = [description[0] for description in cursor.description]
        
        history = [dict(zip(columns, row)) for row in rows]
        
        conn.close()
        return history
    
    async def archive_model(self, name: str, version: str) -> bool:
        """Archive a model."""
        try:
            await self._update_model_status(name, version, 'archived')
            await self._log_model_action(name, version, "archived", "Model archived")
            
            logger.info(f"Model {name} v{version} archived successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to archive model {name} v{version}: {e}")
            return False
    
    async def delete_model(self, name: str, version: str) -> bool:
        """Delete a model from registry."""
        try:
            # Get model info
            model = await self.get_model(name, version)
            if not model:
                return False
            
            # Delete model file
            model_path = Path(model['path'])
            if model_path.exists():
                model_path.unlink()
            
            # Delete from database
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute("DELETE FROM models WHERE name = ? AND version = ?", (name, version))
            conn.commit()
            conn.close()
            
            await self._log_model_action(name, version, "deleted", "Model deleted from registry")
            
            logger.info(f"Model {name} v{version} deleted successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to delete model {name} v{version}: {e}")
            return False
    
    async def cleanup(self):
        """Cleanup registry resources."""
        logger.info("Cleaning up model registry...")
        # Close any open connections, etc.
        self._initialized = False
        logger.info("Model registry cleanup completed")


# Example usage
if __name__ == "__main__":
    import asyncio
    
    async def test_model_registry():
        """Test the model registry functionality."""
        config = {
            'db_path': 'test_registry.db',
            'models_dir': 'test_models',
            'staging_dir': 'test_models/staging',
            'production_dir': 'test_models/production'
        }
        
        registry = ModelRegistry(config)
        await registry.initialize()
        
        try:
            # Test model registration
            model_id = await registry.register_model(
                name='test_model',
                version='1.0.0',
                model_type='lstm',
                path='test_model.pkl',
                metrics={'rmse': 0.1, 'mape': 0.05},
                tags=['test', 'lstm'],
                description='Test model for registry'
            )
            print(f"Registered model: {model_id}")
            
            # Test listing models
            models = await registry.list_models()
            print(f"Found {len(models)} models")
            
            # Test getting specific model
            model = await registry.get_model('test_model', '1.0.0')
            if model:
                print(f"Retrieved model: {model['name']} v{model['version']}")
            
        except Exception as e:
            print(f"Test failed: {e}")
        
        await registry.cleanup()
    
    asyncio.run(test_model_registry())
