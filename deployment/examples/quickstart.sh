#!/bin/bash

# Quickstart script for Stock Market Forecasting API
# This script sets up and runs the API locally using Docker Compose

set -e

echo "🚀 Stock Market Forecasting API Quickstart"
echo "=========================================="

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if Docker is installed
check_docker() {
    print_status "Checking Docker installation..."
    if ! command -v docker &> /dev/null; then
        print_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    if ! command -v docker-compose &> /dev/null; then
        print_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    print_success "Docker and Docker Compose are installed"
}

# Check if required files exist
check_files() {
    print_status "Checking required files..."
    
    required_files=(
        "deployment/docker/Dockerfile"
        "deployment/docker/docker-compose.yml"
        "deployment/docker/requirements.txt"
        "deployment/examples/sample_request.json"
    )
    
    for file in "${required_files[@]}"; do
        if [ ! -f "$file" ]; then
            print_error "Required file not found: $file"
            exit 1
        fi
    done
    
    print_success "All required files found"
}

# Create necessary directories
create_directories() {
    print_status "Creating necessary directories..."
    
    directories=(
        "models/staging"
        "models/production"
        "data"
        "logs"
        "config"
    )
    
    for dir in "${directories[@]}"; do
        mkdir -p "$dir"
        print_status "Created directory: $dir"
    done
    
    print_success "Directories created successfully"
}

# Create sample configuration
create_config() {
    print_status "Creating sample configuration..."
    
    cat > config/api_config.yaml << EOF
api:
  host: "0.0.0.0"
  port: 8000
  workers: 4
  reload: false
  log_level: "info"
  cors_origins: ["*"]
  trusted_hosts: ["*"]

models:
  auto_load: true
  max_models: 10
  model_cache_size: 5
  device: "cpu"
  batch_size: 32
  timeout_seconds: 30

ensemble:
  method: "simple_avg"
  weights:
    lstm: 0.3
    transformer: 0.4
    cnn_lstm: 0.2
    lightweight_transformer: 0.1
  fallback_method: "simple_avg"

preprocessing:
  scaler_type: "standard"
  handle_missing: "mean"
  window_size: 30
  normalize_features: true
  remove_outliers: false
  outlier_threshold: 3.0

registry:
  db_path: "/app/data/registry.db"
  models_dir: "/app/models"
  staging_dir: "/app/models/staging"
  production_dir: "/app/models/production"

metrics:
  enabled: true
  max_history_size: 10000
  collection_interval: 30
  prometheus_port: 9090

logging:
  level: "INFO"
  format: "json"
  file_path: "/app/logs/api.log"
  console_output: true
  service_name: "stock-forecasting-api"

security:
  api_key_enabled: false
  api_key_header: "X-API-Key"
  allowed_api_keys: []
  rate_limit_enabled: false
  rate_limit_requests: 100
  rate_limit_window: 60

monitoring:
  health_check_interval: 30
  readiness_check_interval: 10
  metrics_endpoint: "/metrics"
  health_endpoint: "/health"
  ready_endpoint: "/ready"

deployment:
  environment: "development"
  debug: false
  ssl_enabled: false
EOF
    
    print_success "Configuration file created: config/api_config.yaml"
}

# Build Docker image
build_image() {
    print_status "Building Docker image..."
    
    cd deployment/docker
    docker build -t stock-forecasting-api:latest -f Dockerfile ../..
    cd ../..
    
    print_success "Docker image built successfully"
}

# Start services with Docker Compose
start_services() {
    print_status "Starting services with Docker Compose..."
    
    cd deployment/docker
    docker-compose up -d
    cd ../..
    
    print_success "Services started successfully"
}

# Wait for services to be ready
wait_for_services() {
    print_status "Waiting for services to be ready..."
    
    # Wait for API service
    print_status "Waiting for API service..."
    timeout=60
    counter=0
    
    while [ $counter -lt $timeout ]; do
        if curl -f http://localhost:8000/health &> /dev/null; then
            print_success "API service is ready"
            break
        fi
        
        sleep 2
        counter=$((counter + 2))
        print_status "Waiting for API service... ($counter/$timeout seconds)"
    done
    
    if [ $counter -ge $timeout ]; then
        print_error "API service failed to start within $timeout seconds"
        exit 1
    fi
    
    # Wait for Prometheus
    print_status "Waiting for Prometheus..."
    counter=0
    
    while [ $counter -lt $timeout ]; do
        if curl -f http://localhost:9090 &> /dev/null; then
            print_success "Prometheus is ready"
            break
        fi
        
        sleep 2
        counter=$((counter + 2))
    done
    
    # Wait for Grafana
    print_status "Waiting for Grafana..."
    counter=0
    
    while [ $counter -lt $timeout ]; do
        if curl -f http://localhost:3000 &> /dev/null; then
            print_success "Grafana is ready"
            break
        fi
        
        sleep 2
        counter=$((counter + 2))
    done
}

# Run smoke tests
run_smoke_tests() {
    print_status "Running smoke tests..."
    
    # Test health endpoint
    print_status "Testing health endpoint..."
    if curl -f http://localhost:8000/health; then
        print_success "Health endpoint test passed"
    else
        print_error "Health endpoint test failed"
        exit 1
    fi
    
    # Test readiness endpoint
    print_status "Testing readiness endpoint..."
    if curl -f http://localhost:8000/ready; then
        print_success "Readiness endpoint test passed"
    else
        print_error "Readiness endpoint test failed"
        exit 1
    fi
    
    # Test metrics endpoint
    print_status "Testing metrics endpoint..."
    if curl -f http://localhost:8000/metrics; then
        print_success "Metrics endpoint test passed"
    else
        print_error "Metrics endpoint test failed"
        exit 1
    fi
    
    # Test models endpoint
    print_status "Testing models endpoint..."
    if curl -f http://localhost:8000/models; then
        print_success "Models endpoint test passed"
    else
        print_warning "Models endpoint test failed (expected if no models are loaded)"
    fi
    
    print_success "All smoke tests completed"
}

# Test prediction endpoint
test_prediction() {
    print_status "Testing prediction endpoint..."
    
    if curl -X POST http://localhost:8000/predict \
        -H "Content-Type: application/json" \
        -d @deployment/examples/sample_request.json; then
        print_success "Prediction endpoint test passed"
    else
        print_warning "Prediction endpoint test failed (expected if no models are loaded)"
    fi
}

# Show service information
show_info() {
    echo ""
    echo "🎉 Stock Market Forecasting API is running!"
    echo "=========================================="
    echo ""
    echo "📊 Service URLs:"
    echo "  API:              http://localhost:8000"
    echo "  API Docs:         http://localhost:8000/docs"
    echo "  Health Check:     http://localhost:8000/health"
    echo "  Metrics:          http://localhost:8000/metrics"
    echo "  Prometheus:       http://localhost:9090"
    echo "  Grafana:          http://localhost:3000 (admin/admin123)"
    echo "  Redis:            localhost:6379"
    echo "  PostgreSQL:       localhost:5432"
    echo ""
    echo "🔧 Management Commands:"
    echo "  View logs:        docker-compose -f deployment/docker/docker-compose.yml logs -f"
    echo "  Stop services:    docker-compose -f deployment/docker/docker-compose.yml down"
    echo "  Restart API:      docker-compose -f deployment/docker/docker-compose.yml restart api"
    echo ""
    echo "📝 Sample API Usage:"
    echo "  curl -X POST http://localhost:8000/predict \\"
    echo "    -H 'Content-Type: application/json' \\"
    echo "    -d @deployment/examples/sample_request.json"
    echo ""
    echo "📚 Documentation:"
    echo "  API Documentation: http://localhost:8000/docs"
    echo "  README:           deployment/README_DEPLOYMENT.md"
    echo ""
}

# Cleanup function
cleanup() {
    print_status "Cleaning up..."
    cd deployment/docker
    docker-compose down
    cd ../..
    print_success "Cleanup completed"
}

# Main execution
main() {
    echo "Starting Stock Market Forecasting API setup..."
    echo ""
    
    # Check prerequisites
    check_docker
    check_files
    
    # Setup
    create_directories
    create_config
    build_image
    start_services
    
    # Wait and test
    wait_for_services
    run_smoke_tests
    test_prediction
    
    # Show information
    show_info
    
    print_success "Quickstart completed successfully!"
    echo ""
    echo "Press Ctrl+C to stop all services"
    
    # Keep script running and handle cleanup on exit
    trap cleanup EXIT
    
    # Wait for user interrupt
    while true; do
        sleep 1
    done
}

# Handle script arguments
case "${1:-}" in
    "stop")
        cleanup
        ;;
    "restart")
        cleanup
        sleep 2
        main
        ;;
    "test")
        run_smoke_tests
        test_prediction
        ;;
    "info")
        show_info
        ;;
    *)
        main
        ;;
esac
