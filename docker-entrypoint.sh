#!/bin/bash
# Docker entrypoint script for AutoML Pipeline

set -e

echo "========================================="
echo "Starting AutoML Pipeline Services..."
echo "========================================="

# Initialize Qdrant collections
echo "Initializing Qdrant..."
python -c "from infrastructure.enhanced_qdrant_manager import EnhancedQdrantManager; EnhancedQdrantManager()" 2>/dev/null || echo "Qdrant init skipped (optional)"

# Initialize MLflow
echo "Initializing MLflow..."
python -c "from infrastructure.mlflow_integration import AutoMLTracker; AutoMLTracker()" 2>/dev/null || echo "MLflow init skipped (optional)"

echo "========================================="
echo "Starting API server on port 8000..."
echo "========================================="

# Start FastAPI server
exec uvicorn api_server:app --host 0.0.0.0 --port 8000 --log-level info
