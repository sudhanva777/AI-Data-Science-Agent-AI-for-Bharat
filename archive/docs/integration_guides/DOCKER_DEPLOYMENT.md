# Docker Deployment Configuration

## 1. Dockerfile

```dockerfile
# Dockerfile
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama (for embeddings)
RUN curl -fsSL https://ollama.com/install.sh | sh

# Copy requirements
COPY requirements_complete.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements_complete.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p /app/qdrant_storage \
    /app/mlruns \
    /app/outputs \
    /app/api_outputs

# Pull Ollama models
RUN ollama serve & sleep 5 && \
    ollama pull nomic-embed-text && \
    ollama pull llama3 && \
    pkill ollama

# Expose ports
EXPOSE 8000 5000 11434

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start script
COPY docker-entrypoint.sh /
RUN chmod +x /docker-entrypoint.sh

ENTRYPOINT ["/docker-entrypoint.sh"]
```

## 2. Docker Compose

```yaml
# docker-compose.yml
version: '3.8'

services:
  # Main AutoML API
  automl-api:
    build: .
    container_name: automl-api
    ports:
      - "8000:8000"  # FastAPI
      - "11434:11434"  # Ollama
    volumes:
      - ./qdrant_storage:/app/qdrant_storage
      - ./mlruns:/app/mlruns
      - ./outputs:/app/outputs
      - ./api_outputs:/app/api_outputs
    environment:
      - OLLAMA_HOST=http://localhost:11434
      - MLFLOW_TRACKING_URI=file:///app/mlruns
    networks:
      - automl-network
    restart: unless-stopped
  
  # MLflow Tracking Server
  mlflow:
    image: ghcr.io/mlflow/mlflow:latest
    container_name: mlflow-server
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlflow/mlruns
    command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri file:///mlflow/mlruns --default-artifact-root file:///mlflow/mlruns
    networks:
      - automl-network
    restart: unless-stopped
  
  # Prometheus (monitoring)
  prometheus:
    image: prom/prometheus:latest
    container_name: prometheus
    ports:
      - "9090:9090"
    volumes:
      - ./monitoring/prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
    networks:
      - automl-network
    restart: unless-stopped
  
  # Grafana (dashboards)
  grafana:
    image: grafana/grafana:latest
    container_name: grafana
    ports:
      - "3000:3000"
    volumes:
      - grafana-data:/var/lib/grafana
      - ./monitoring/grafana-datasources.yml:/etc/grafana/provisioning/datasources/datasources.yml
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
      - GF_USERS_ALLOW_SIGN_UP=false
    networks:
      - automl-network
    restart: unless-stopped
    depends_on:
      - prometheus

networks:
  automl-network:
    driver: bridge

volumes:
  prometheus-data:
  grafana-data:
```

## 3. Docker Entrypoint Script

```bash
#!/bin/bash
# docker-entrypoint.sh

set -e

echo "Starting AutoML Pipeline Services..."

# Start Ollama in background
echo "Starting Ollama..."
ollama serve &
sleep 5

# Ensure models are pulled
echo "Checking Ollama models..."
ollama pull nomic-embed-text 2>/dev/null || true
ollama pull llama3 2>/dev/null || true

# Initialize Qdrant collections
echo "Initializing Qdrant..."
python -c "from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager; EnhancedQdrantManager()" || true

# Start FastAPI server
echo "Starting API server..."
exec uvicorn api_server:app --host 0.0.0.0 --port 8000 --log-level info
```

## 4. Prometheus Configuration

```yaml
# monitoring/prometheus.yml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

scrape_configs:
  - job_name: 'automl-api'
    static_configs:
      - targets: ['automl-api:8000']
    metrics_path: '/metrics'
  
  - job_name: 'mlflow'
    static_configs:
      - targets: ['mlflow:5000']
  
  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']
```

## 5. Grafana Datasource

```yaml
# monitoring/grafana-datasources.yml
apiVersion: 1

datasources:
  - name: Prometheus
    type: prometheus
    access: proxy
    url: http://prometheus:9090
    isDefault: true
    editable: true
```

## 6. .dockerignore

```
# .dockerignore
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
ENV/
.venv
*.egg-info/
dist/
build/
.git/
.gitignore
*.md
!README.md
.DS_Store
*.log
mlruns/
qdrant_storage/
outputs/
api_outputs/
.pytest_cache/
.coverage
htmlcov/
```

## 7. Environment Variables

```bash
# .env.example
# Copy to .env and configure

# Ollama Configuration
OLLAMA_HOST=http://localhost:11434
OLLAMA_NUM_PARALLEL=4

# MLflow Configuration
MLFLOW_TRACKING_URI=file:///app/mlruns
MLFLOW_EXPERIMENT_NAME=automl_pipeline

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4

# Qdrant Configuration
QDRANT_PATH=/app/qdrant_storage

# Model Configuration
MODEL_CACHE_SIZE=5
MAX_TRAINING_JOBS=3

# Monitoring
ENABLE_METRICS=true
METRICS_PORT=8001
```

## Usage

### Build and Run

```bash
# Build image
docker-compose build

# Start all services
docker-compose up -d

# Check logs
docker-compose logs -f automl-api

# Stop services
docker-compose down

# Full cleanup (including volumes)
docker-compose down -v
```

### Access Services

- **AutoML API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **MLflow UI**: http://localhost:5000
- **Grafana**: http://localhost:3000 (admin/admin)
- **Prometheus**: http://localhost:9090

### Test Deployment

```bash
# Health check
curl http://localhost:8000/health

# Upload file and train
curl -X POST "http://localhost:8000/train" \
  -F "file=@data.csv" \
  -F "target_column=target" \
  -F "use_rl=true"

# Get job status
curl http://localhost:8000/jobs/{job_id}

# Make prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "feature1": 1.5,
      "feature2": "A",
      "feature3": 100
    }
  }'
```

## Production Considerations

1. **Security**:
   - Add authentication (JWT tokens)
   - Use HTTPS (nginx reverse proxy)
   - Set secure passwords
   - Enable CORS properly

2. **Scaling**:
   - Use Kubernetes for multi-node
   - Add load balancer
   - Separate Qdrant to dedicated instance
   - Use remote MLflow tracking server

3. **Monitoring**:
   - Set up alerts in Grafana
   - Add custom metrics
   - Log aggregation (ELK stack)
   - Error tracking (Sentry)

4. **Backup**:
   - Backup Qdrant volumes
   - Backup MLflow artifacts
   - Model versioning strategy
   - Database backups

## Cloud Deployment Options

### AWS
```bash
# Use ECS or EKS
# Store models in S3
# Use RDS for metadata
```

### Google Cloud
```bash
# Use Cloud Run or GKE
# Store models in GCS
# Use Cloud SQL
```

### Azure
```bash
# Use Azure Container Instances or AKS
# Store models in Blob Storage
# Use Azure SQL
```
