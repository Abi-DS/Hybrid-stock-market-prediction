"""
FastAPI Inference Service for Stock Market Forecasting

This module provides REST API endpoints for real-time stock price prediction
using ensemble methods combining multiple deep learning models.

Endpoints:
- POST /predict - Single prediction request
- POST /predict_batch - Batch prediction request
- POST /predict_stream - Streaming prediction endpoint
- GET /models - List available models and versions
- POST /models/register - Register new model version
- GET /health - Health check endpoint
- GET /ready - Readiness probe endpoint
"""

import asyncio
import logging
import time
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import json

from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import uvicorn
import numpy as np
import pandas as pd
import torch
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

# Import our custom modules
import sys
sys.path.append(str(Path(__file__).parent.parent))

from ensemble_engine import EnsembleEngine, EnsembleConfig, ModelPrediction, load_ensemble_config
from serving.model_server import ModelServer, ModelLoader
from serving.preprocess_service import PreprocessService
from registry.registry_integration import ModelRegistry
from utils.logger import get_logger
from utils.metrics import MetricsCollector
from utils.config import load_config

# Configure logging
logger = get_logger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Stock Market Forecasting API",
    description="Real-time stock price prediction using ensemble deep learning models",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["*"]  # Configure appropriately for production
)

# Prometheus metrics
REQUEST_COUNT = Counter('api_requests_total', 'Total API requests', ['method', 'endpoint', 'status'])
REQUEST_DURATION = Histogram('api_request_duration_seconds', 'Request duration', ['method', 'endpoint'])
PREDICTION_LATENCY = Histogram('prediction_latency_seconds', 'Prediction latency', ['model_type'])
MODEL_LOAD_TIME = Histogram('model_load_time_seconds', 'Model loading time', ['model_name'])
ACTIVE_MODELS = Gauge('active_models_total', 'Number of active models')
PREDICTION_ERRORS = Counter('prediction_errors_total', 'Prediction errors', ['error_type'])

# Global variables
model_server: Optional[ModelServer] = None
ensemble_engine: Optional[EnsembleEngine] = None
preprocess_service: Optional[PreprocessService] = None
model_registry: Optional[ModelRegistry] = None
metrics_collector: Optional[MetricsCollector] = None
config: Optional[Dict[str, Any]] = None


# Pydantic models for request/response
class PredictionRequest(BaseModel):
    """Single prediction request model."""
    symbol: str = Field(..., description="Stock symbol (e.g., 'RELIANCE.NS')")
    as_of: str = Field(..., description="Date for prediction (YYYY-MM-DD)")
    window: List[List[float]] = Field(..., description="Feature window (N x M matrix)")
    model: str = Field(default="ensemble", description="Model type: ensemble, lstm, transformer, etc.")
    version: Optional[str] = Field(default=None, description="Specific model version")
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0, description="Minimum confidence threshold")
    
    @validator('as_of')
    def validate_date(cls, v):
        try:
            datetime.strptime(v, '%Y-%m-%d')
            return v
        except ValueError:
            raise ValueError('Date must be in YYYY-MM-DD format')
    
    @validator('window')
    def validate_window(cls, v):
        if not v or len(v) == 0:
            raise ValueError('Window cannot be empty')
        if not all(isinstance(row, list) for row in v):
            raise ValueError('Window must be a list of lists')
        return v


class BatchPredictionRequest(BaseModel):
    """Batch prediction request model."""
    requests: List[PredictionRequest] = Field(..., description="List of prediction requests")
    max_concurrent: int = Field(default=10, ge=1, le=100, description="Maximum concurrent predictions")


class PredictionResponse(BaseModel):
    """Prediction response model."""
    request_id: str = Field(..., description="Unique request identifier")
    symbol: str = Field(..., description="Stock symbol")
    predictions: List[Dict[str, Any]] = Field(..., description="Prediction results")
    meta: Dict[str, Any] = Field(..., description="Metadata about the prediction")
    timestamp: str = Field(..., description="Response timestamp")


class ModelInfo(BaseModel):
    """Model information model."""
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    type: str = Field(..., description="Model type")
    status: str = Field(..., description="Model status")
    metrics: Dict[str, float] = Field(..., description="Model performance metrics")
    last_updated: str = Field(..., description="Last update timestamp")


class ModelRegistrationRequest(BaseModel):
    """Model registration request model."""
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    type: str = Field(..., description="Model type")
    path: str = Field(..., description="Model file path")
    metrics: Dict[str, float] = Field(..., description="Model performance metrics")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")


# Dependency injection
async def get_model_server() -> ModelServer:
    """Get model server instance."""
    if model_server is None:
        raise HTTPException(status_code=503, detail="Model server not initialized")
    return model_server


async def get_ensemble_engine() -> EnsembleEngine:
    """Get ensemble engine instance."""
    if ensemble_engine is None:
        raise HTTPException(status_code=503, detail="Ensemble engine not initialized")
    return ensemble_engine


async def get_preprocess_service() -> PreprocessService:
    """Get preprocess service instance."""
    if preprocess_service is None:
        raise HTTPException(status_code=503, detail="Preprocess service not initialized")
    return preprocess_service


async def get_model_registry() -> ModelRegistry:
    """Get model registry instance."""
    if model_registry is None:
        raise HTTPException(status_code=503, detail="Model registry not initialized")
    return model_registry


# Startup and shutdown events
@app.on_event("startup")
async def startup_event():
    """Initialize services on startup."""
    global model_server, ensemble_engine, preprocess_service, model_registry, metrics_collector, config
    
    try:
        logger.info("Starting Stock Market Forecasting API...")
        
        # Load configuration
        config = load_config()
        logger.info("Configuration loaded")
        
        # Initialize metrics collector
        metrics_collector = MetricsCollector(config.get('metrics', {}))
        logger.info("Metrics collector initialized")
        
        # Initialize model registry
        model_registry = ModelRegistry(config.get('registry', {}))
        await model_registry.initialize()
        logger.info("Model registry initialized")
        
        # Initialize preprocess service
        preprocess_service = PreprocessService(config.get('preprocessing', {}))
        logger.info("Preprocess service initialized")
        
        # Initialize model server
        model_server = ModelServer(config.get('models', {}), model_registry)
        await model_server.initialize()
        logger.info("Model server initialized")
        
        # Initialize ensemble engine
        ensemble_config = load_ensemble_config(config.get('ensemble_config_path', 'config/ensemble_config.yaml'))
        ensemble_engine = EnsembleEngine(ensemble_config)
        logger.info("Ensemble engine initialized")
        
        # Update active models gauge
        active_models = await model_server.get_active_models()
        ACTIVE_MODELS.set(len(active_models))
        
        logger.info("API startup completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize API: {e}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("Shutting down Stock Market Forecasting API...")
    
    if model_server:
        await model_server.cleanup()
    
    if model_registry:
        await model_registry.cleanup()
    
    logger.info("API shutdown completed")


# Middleware for request logging and metrics
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log requests and collect metrics."""
    start_time = time.time()
    
    # Process request
    response = await call_next(request)
    
    # Calculate duration
    duration = time.time() - start_time
    
    # Update metrics
    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code
    ).inc()
    
    REQUEST_DURATION.labels(
        method=request.method,
        endpoint=request.url.path
    ).observe(duration)
    
    # Log request
    logger.info(
        f"{request.method} {request.url.path} - {response.status_code} - {duration:.3f}s"
    )
    
    return response


# API Endpoints
@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    background_tasks: BackgroundTasks,
    model_server: ModelServer = Depends(get_model_server),
    ensemble_engine: EnsembleEngine = Depends(get_ensemble_engine),
    preprocess_service: PreprocessService = Depends(get_preprocess_service)
):
    """Make a single stock price prediction."""
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    try:
        logger.info(f"Processing prediction request {request_id} for {request.symbol}")
        
        # Preprocess input data
        processed_window = await preprocess_service.preprocess_window(
            request.window, 
            request.symbol,
            fast_path=True
        )
        
        # Get predictions from individual models
        model_predictions = []
        
        if request.model == "ensemble":
            # Get predictions from all available models
            available_models = await model_server.get_available_models()
            
            for model_name in available_models:
                try:
                    prediction = await model_server.predict(
                        model_name=model_name,
                        version=request.version,
                        input_data=processed_window,
                        symbol=request.symbol
                    )
                    
                    model_prediction = ModelPrediction(
                        model_name=model_name,
                        model_version=prediction.get('version', 'unknown'),
                        prediction=prediction['prediction'],
                        confidence=prediction.get('confidence', 0.5),
                        metadata=prediction.get('metadata', {})
                    )
                    
                    model_predictions.append(model_prediction)
                    
                except Exception as e:
                    logger.warning(f"Failed to get prediction from {model_name}: {e}")
                    PREDICTION_ERRORS.labels(error_type="model_prediction_failed").inc()
                    continue
            
            if not model_predictions:
                raise HTTPException(status_code=500, detail="No model predictions available")
            
            # Add predictions to ensemble engine
            ensemble_engine.clear_predictions()
            for pred in model_predictions:
                ensemble_engine.add_prediction(pred)
            
            # Get ensemble prediction
            ensemble_result = ensemble_engine.get_ensemble_prediction()
            
            # Check confidence threshold
            if ensemble_result['confidence'] < request.confidence_threshold:
                logger.warning(f"Low confidence prediction: {ensemble_result['confidence']}")
            
            prediction_result = {
                'date': request.as_of,
                'pred_close': ensemble_result['prediction'],
                'confidence': ensemble_result['confidence'],
                'model': 'ensemble',
                'version': 'ensemble',
                'variance': ensemble_result.get('variance', 0.0),
                'std': ensemble_result.get('std', 0.0)
            }
            
        else:
            # Single model prediction
            prediction = await model_server.predict(
                model_name=request.model,
                version=request.version,
                input_data=processed_window,
                symbol=request.symbol
            )
            
            prediction_result = {
                'date': request.as_of,
                'pred_close': prediction['prediction'],
                'confidence': prediction.get('confidence', 0.5),
                'model': request.model,
                'version': prediction.get('version', 'unknown')
            }
        
        # Calculate latency
        latency = time.time() - start_time
        PREDICTION_LATENCY.labels(model_type=request.model).observe(latency)
        
        # Prepare response
        response = PredictionResponse(
            request_id=request_id,
            symbol=request.symbol,
            predictions=[prediction_result],
            meta={
                'latency_ms': latency * 1000,
                'model_type': request.model,
                'version': prediction_result.get('version', 'unknown'),
                'confidence_threshold': request.confidence_threshold,
                'window_size': len(request.window),
                'features_count': len(request.window[0]) if request.window else 0
            },
            timestamp=datetime.now().isoformat()
        )
        
        # Log prediction for monitoring (background task)
        background_tasks.add_task(
            log_prediction,
            request_id=request_id,
            symbol=request.symbol,
            prediction=prediction_result,
            latency=latency,
            model_type=request.model
        )
        
        logger.info(f"Prediction completed for {request.symbol}: {prediction_result['pred_close']}")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed for request {request_id}: {e}")
        PREDICTION_ERRORS.labels(error_type="prediction_failed").inc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict_batch", response_model=List[PredictionResponse])
async def predict_batch(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    model_server: ModelServer = Depends(get_model_server),
    ensemble_engine: EnsembleEngine = Depends(get_ensemble_engine),
    preprocess_service: PreprocessService = Depends(get_preprocess_service)
):
    """Make batch predictions."""
    logger.info(f"Processing batch prediction with {len(request.requests)} requests")
    
    results = []
    semaphore = asyncio.Semaphore(request.max_concurrent)
    
    async def process_single_request(pred_request: PredictionRequest) -> PredictionResponse:
        async with semaphore:
            return await predict(
                pred_request,
                background_tasks,
                model_server,
                ensemble_engine,
                preprocess_service
            )
    
    # Process requests concurrently
    tasks = [process_single_request(req) for req in request.requests]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Handle exceptions
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            logger.error(f"Batch request {i} failed: {result}")
            processed_results.append(
                PredictionResponse(
                    request_id=str(uuid.uuid4()),
                    symbol=request.requests[i].symbol,
                    predictions=[],
                    meta={'error': str(result)},
                    timestamp=datetime.now().isoformat()
                )
            )
        else:
            processed_results.append(result)
    
    return processed_results


@app.post("/predict_stream")
async def predict_stream(
    request: Request,
    background_tasks: BackgroundTasks,
    model_server: ModelServer = Depends(get_model_server),
    ensemble_engine: EnsembleEngine = Depends(get_ensemble_engine),
    preprocess_service: PreprocessService = Depends(get_preprocess_service)
):
    """Streaming prediction endpoint for real-time processing."""
    # This would implement streaming predictions
    # For now, return a placeholder response
    return JSONResponse(
        content={
            "message": "Streaming endpoint not yet implemented",
            "status": "coming_soon"
        }
    )


@app.get("/models", response_model=List[ModelInfo])
async def list_models(
    model_registry: ModelRegistry = Depends(get_model_registry),
    model_server: ModelServer = Depends(get_model_server)
):
    """List all available models and their information."""
    try:
        # Get models from registry
        registry_models = await model_registry.list_models()
        
        # Get active models from server
        active_models = await model_server.get_active_models()
        
        # Combine information
        model_info = []
        for model in registry_models:
            is_active = model['name'] in active_models
            model_info.append(ModelInfo(
                name=model['name'],
                version=model['version'],
                type=model.get('type', 'unknown'),
                status='active' if is_active else 'inactive',
                metrics=model.get('metrics', {}),
                last_updated=model.get('last_updated', 'unknown')
            ))
        
        return model_info
        
    except Exception as e:
        logger.error(f"Failed to list models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")


@app.post("/models/register")
async def register_model(
    request: ModelRegistrationRequest,
    model_registry: ModelRegistry = Depends(get_model_registry)
):
    """Register a new model version."""
    try:
        logger.info(f"Registering model {request.name} version {request.version}")
        
        # Register model in registry
        model_id = await model_registry.register_model(
            name=request.name,
            version=request.version,
            model_type=request.type,
            path=request.path,
            metrics=request.metrics,
            metadata=request.metadata
        )
        
        return {
            "message": "Model registered successfully",
            "model_id": model_id,
            "name": request.name,
            "version": request.version
        }
        
    except Exception as e:
        logger.error(f"Failed to register model: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to register model: {str(e)}")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    try:
        # Check if all services are healthy
        health_status = {
            "status": "healthy",
            "timestamp": datetime.now().isoformat(),
            "services": {
                "model_server": model_server is not None,
                "ensemble_engine": ensemble_engine is not None,
                "preprocess_service": preprocess_service is not None,
                "model_registry": model_registry is not None,
                "metrics_collector": metrics_collector is not None
            }
        }
        
        # Check if any service is unhealthy
        if not all(health_status["services"].values()):
            health_status["status"] = "unhealthy"
            return JSONResponse(
                status_code=503,
                content=health_status
            )
        
        return health_status
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
        )


@app.get("/ready")
async def readiness_check(
    model_server: ModelServer = Depends(get_model_server),
    ensemble_engine: EnsembleEngine = Depends(get_ensemble_engine)
):
    """Readiness probe endpoint."""
    try:
        # Check if models are loaded and ready
        active_models = await model_server.get_active_models()
        
        if not active_models:
            return JSONResponse(
                status_code=503,
                content={
                    "status": "not_ready",
                    "reason": "No models loaded",
                    "timestamp": datetime.now().isoformat()
                }
            )
        
        return {
            "status": "ready",
            "active_models": len(active_models),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        return JSONResponse(
            status_code=503,
            content={
                "status": "not_ready",
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
        )


@app.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


# Background tasks
async def log_prediction(
    request_id: str,
    symbol: str,
    prediction: Dict[str, Any],
    latency: float,
    model_type: str
):
    """Log prediction for monitoring and analysis."""
    try:
        if metrics_collector:
            await metrics_collector.log_prediction(
                request_id=request_id,
                symbol=symbol,
                prediction=prediction,
                latency=latency,
                model_type=model_type
            )
    except Exception as e:
        logger.error(f"Failed to log prediction: {e}")


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": exc.detail,
            "status_code": exc.status_code,
            "timestamp": datetime.now().isoformat()
        }
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "status_code": 500,
            "timestamp": datetime.now().isoformat()
        }
    )


# Main entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Stock Market Forecasting API")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers")
    parser.add_argument("--config", default="config/api_config.yaml", help="Configuration file")
    
    args = parser.parse_args()
    
    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=False,
        log_level="info"
    )
