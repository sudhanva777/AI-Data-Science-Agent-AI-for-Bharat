# Dockerfile for AutoML Pipeline
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements_complete.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements_complete.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p /app/qdrant_storage \
    /app/mlruns \
    /app/outputs \
    /app/api_outputs \
    /app/databases

# Expose ports
# 8000: FastAPI
# 5000: MLflow (optional)
EXPOSE 8000 5000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start script
COPY docker-entrypoint.sh /
RUN chmod +x /docker-entrypoint.sh

ENTRYPOINT ["/docker-entrypoint.sh"]
