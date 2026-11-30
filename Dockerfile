# ==============================================================================
# Dockerfile for Hugging Face Spaces (Port 7860) & Production Deployment
# Multi-Modal Satellite Palm Detection & Radar-Guided Cloud-MAE DSS
# ==============================================================================

FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

WORKDIR /app

# Install system runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch CPU (Optimized for free CPU Hugging Face Spaces)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install Python requirements (installs gis-kmutnb-core directly from GitHub)
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend, frontend, scripts
COPY backend/ /app/backend/
COPY frontend/ /app/frontend/
COPY scripts/ /app/scripts/

# Create runtime directories with write permissions
RUN mkdir -p /app/outputs /app/uploads /app/logs /app/checkpoints && \
    chmod -R 777 /app

EXPOSE 7860
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:7860/api/health || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "7860"]
