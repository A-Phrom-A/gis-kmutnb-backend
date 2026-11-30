# ==============================================================================
# Dockerfile for GISxKMUTNB — Multi-Modal Satellite Palm Detection & Cloud-MAE
# Supports both GPU (NVIDIA Container Toolkit) and CPU inference.
# ==============================================================================

FROM python:3.11-slim

# Avoid interactive prompts and ensure unbuffered output
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

WORKDIR /app

# Install essential system build dependencies and runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgomp1 \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and packaging tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 support (falls back to CPU gracefully if no GPU available)
RUN pip install --no-cache-dir \
    torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Copy dependency specifications first for Docker layer caching
COPY requirements.txt pyproject.toml /app/

# Install Python requirements and web dependencies
RUN pip install --no-cache-dir -r requirements.txt \
    fastapi uvicorn python-multipart pydantic

# Copy project source code
COPY lib1_fusion/ /app/lib1_fusion/
COPY lib2_vitpalm/ /app/lib2_vitpalm/
COPY lib3_geoai/ /app/lib3_geoai/
COPY backend/ /app/backend/
COPY frontend/ /app/frontend/
COPY configs/ /app/configs/
COPY scripts/ /app/scripts/

# Install the project in editable / local package mode
RUN pip install --no-cache-dir -e .

# Create necessary runtime directories
RUN mkdir -p /app/outputs /app/uploads /app/logs /app/checkpoints

# Expose Web Port
EXPOSE 7860
EXPOSE 8080

# Healthcheck
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8080/api/health || exit 1

# Launch FastAPI Web Server
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
