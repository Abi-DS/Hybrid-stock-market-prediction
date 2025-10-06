#!/bin/bash
# Stock Forecasting API Demo Script

echo "Starting Stock Forecasting API Demo..."

# Start the API
echo "Starting API with demo data..."
docker-compose -f deployment/infra/docker-compose.yml -f deployment/demo_outputs/docker-compose.override.yml up -d

# Wait for API to be ready
echo "Waiting for API to be ready..."
sleep 30

# Test endpoints
echo "Testing API endpoints..."

# Health check
echo "Health check:"
curl -s http://localhost:8000/health | jq '.'

# List models
echo "Available models:"
curl -s http://localhost:8000/models | jq '.'

# Single prediction
echo "Single prediction:"
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @deployment/demo_outputs/sample_single_request.json | jq '.'

# Batch prediction
echo "Batch prediction:"
curl -s -X POST http://localhost:8000/predict_batch \
  -H "Content-Type: application/json" \
  -d @deployment/demo_outputs/sample_batch_request.json | jq '.'

echo "Demo completed!"
echo "API is running at http://localhost:8000"
echo "Check logs: docker-compose logs -f api"
